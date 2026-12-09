#include "safe_joint_controller/safe_joint_controller.hpp"

#include <algorithm>

#include "hardware_interface/loaned_command_interface.hpp"
#include "hardware_interface/loaned_state_interface.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"

namespace safe_joint_controller
{

SafeJointController::SafeJointController()
: controller_interface::ControllerInterface()
{
}

// Parameters only: the Pinocchio model is built in on_configure.
controller_interface::CallbackReturn SafeJointController::on_init()
{
  try
  {
    auto node = get_node();

    node->declare_parameter<std::vector<std::string>>("active_joint_names", {});
    node->declare_parameter<std::vector<std::string>>("passive_joint_names", {});
    node->declare_parameter<std::vector<double>>("max_delta_per_joint", {});
    node->declare_parameter<std::vector<double>>("max_accel", {});
    node->declare_parameter<int>("col_checking_horizon_steps", 5);
    node->declare_parameter<double>("col_checking_horizon_time", 0.15);
    node->declare_parameter<double>("control_period", 0.008);
    node->declare_parameter<double>("ik_timeout", 0.1);
    node->declare_parameter<double>("ik_period", 1.0 / 60.0);
    node->declare_parameter<double>("collision_margin", 0.02);
    node->declare_parameter<double>("joint_limit_margin", 0.05);
    node->declare_parameter<std::string>("robot_description_topic", "robot_description");
    node->declare_parameter<std::string>(
      "robot_description_semantic_topic", "robot_description_semantic");
    node->declare_parameter<std::string>("target_topic", "~/target");
    node->declare_parameter<double>("robot_description_timeout", robot_description_timeout_);
    node->declare_parameter<bool>("publish_command", false);

    active_joint_names_ = node->get_parameter("active_joint_names").as_string_array();
    passive_joint_names_ = node->get_parameter("passive_joint_names").as_string_array();
    robot_description_topic_ = node->get_parameter("robot_description_topic").as_string();
    robot_description_semantic_topic_ =
      node->get_parameter("robot_description_semantic_topic").as_string();
    target_topic_ = node->get_parameter("target_topic").as_string();
    robot_description_timeout_ = node->get_parameter("robot_description_timeout").as_double();

    if (active_joint_names_.empty())
    {
      RCLCPP_ERROR(node->get_logger(), "on_init: parameter 'active_joint_names' is empty");
      return controller_interface::CallbackReturn::ERROR;
    }
  }
  catch (const std::exception & e)
  {
    RCLCPP_ERROR(get_node()->get_logger(), "on_init: exception: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }

  return controller_interface::CallbackReturn::SUCCESS;
}

// URDF and SRDF are read as XML strings from latched (transient_local) topics.
bool SafeJointController::fetch_robot_description()
{
  auto node = get_node();
  const auto timeout = std::chrono::duration<double>(robot_description_timeout_);

  rclcpp::QoS qos(1);
  qos.transient_local().reliable();

  {
    auto promise = std::make_shared<std::promise<std::string>>();
    auto future = promise->get_future();

    auto sub_urdf = node->create_subscription<std_msgs::msg::String>(
      robot_description_topic_, qos,
      [promise](const std_msgs::msg::String::SharedPtr msg)
      {
        promise->set_value(msg->data);
      });

    if (future.wait_for(timeout) != std::future_status::ready)
    {
      RCLCPP_ERROR(
        node->get_logger(), "fetch_robot_description: timeout waiting for URDF topic '%s'",
        robot_description_topic_.c_str());
      return false;
    }
    urdf_xml_ = future.get();

    if (urdf_xml_.empty())
    {
      RCLCPP_ERROR(node->get_logger(), "fetch_robot_description: received empty URDF");
      return false;
    }
  }
  {
    auto promise = std::make_shared<std::promise<std::string>>();
    auto future = promise->get_future();

    auto sub_srdf = node->create_subscription<std_msgs::msg::String>(
      robot_description_semantic_topic_, qos,
      [promise](const std_msgs::msg::String::SharedPtr msg)
      {
        promise->set_value(msg->data);
      });

    if (future.wait_for(timeout) != std::future_status::ready)
    {
      RCLCPP_WARN(
        node->get_logger(),
        "fetch_robot_description: timeout waiting for SRDF topic '%s', only adjacent collision pairs will be filtered",
        robot_description_semantic_topic_.c_str());
      srdf_xml_.clear();
    }
    else
    {
      srdf_xml_ = future.get();
      if (srdf_xml_.empty())
      {
        RCLCPP_WARN(
          node->get_logger(),
          "fetch_robot_description: received empty SRDF on '%s'",
          robot_description_semantic_topic_.c_str());
      }
    }
  }

  return true;
}

// state_joint_names_ must be set here: *_interface_configuration() is queried after on_configure.
controller_interface::CallbackReturn SafeJointController::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  auto node = get_node();

  if (!fetch_robot_description())
  {
    return controller_interface::CallbackReturn::ERROR;
  }

  try
  {
    controller_.build_robot_model(urdf_xml_, srdf_xml_);
    controller_.build_convert_table(active_joint_names_, passive_joint_names_);

    const auto col_checking_horizon_steps =
      node->get_parameter("col_checking_horizon_steps").as_int();
    const auto col_checking_horizon_time =
      node->get_parameter("col_checking_horizon_time").as_double();
    const auto control_period = node->get_parameter("control_period").as_double();
    const auto ik_timeout = node->get_parameter("ik_timeout").as_double();
    const auto ik_period = node->get_parameter("ik_period").as_double();
    const auto collision_margin = node->get_parameter("collision_margin").as_double();
    const auto joint_limit_margin = node->get_parameter("joint_limit_margin").as_double();

    controller_.set_safety_parameters(
      static_cast<int>(col_checking_horizon_steps), col_checking_horizon_time, control_period,
      ik_timeout, ik_period, collision_margin, joint_limit_margin);

    controller_.set_max_delta_per_joint(
      node->get_parameter("max_delta_per_joint").as_double_array());
    controller_.set_max_accel(node->get_parameter("max_accel").as_double_array());
  }
  catch (const std::exception & e)
  {
    RCLCPP_ERROR(node->get_logger(), "on_configure: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }

  // Same order (active then passive) as Controller::build_convert_table.
  state_joint_names_ = active_joint_names_;
  state_joint_names_.insert(
    state_joint_names_.end(), passive_joint_names_.begin(), passive_joint_names_.end());

  positions_ros_rt_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(state_joint_names_.size()));
  velocities_ros_rt_ =
    Eigen::VectorXd::Zero(static_cast<Eigen::Index>(state_joint_names_.size()));

  // Non-RT callback; samples reach update() through Controller's RealtimeBuffer.
  ik_subscription_ = node->create_subscription<sensor_msgs::msg::JointState>(
    target_topic_, rclcpp::SystemDefaultsQoS(),
    std::bind(&SafeJointController::ik_callback, this, std::placeholders::_1));

  // Off by default: nothing is created and update() skips it.
  rt_command_publisher_.reset();
  command_publisher_.reset();
  if (node->get_parameter("publish_command").as_bool())
  {
    command_publisher_ = node->create_publisher<sensor_msgs::msg::JointState>(
      "~/command", rclcpp::SystemDefaultsQoS());
    rt_command_publisher_ =
      std::make_unique<realtime_tools::RealtimePublisher<sensor_msgs::msg::JointState>>(
      command_publisher_);
    command_msg_.name = active_joint_names_;
    command_msg_.position.assign(active_joint_names_.size(), 0.0);
  }

  return controller_interface::CallbackReturn::SUCCESS;
}

// Joints are matched by name, not by message order.
void SafeJointController::ik_callback(const sensor_msgs::msg::JointState::SharedPtr msg)
{
  Eigen::VectorXd q_ik(static_cast<Eigen::Index>(active_joint_names_.size()));
  Eigen::VectorXd qdot_ik(static_cast<Eigen::Index>(active_joint_names_.size()));

  for (size_t i = 0; i < active_joint_names_.size(); ++i)
  {
    const auto it = std::find(msg->name.begin(), msg->name.end(), active_joint_names_[i]);
    if (it == msg->name.end())
    {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "ik_callback: active joint '%s' missing from IK message, sample ignored",
        active_joint_names_[i].c_str());
      return;
    }

    const auto idx = static_cast<size_t>(std::distance(msg->name.begin(), it));
    if (idx >= msg->position.size() || idx >= msg->velocity.size())
    {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "ik_callback: missing position/velocity for '%s', sample ignored",
        active_joint_names_[i].c_str());
      return;
    }

    q_ik[static_cast<Eigen::Index>(i)] = msg->position[idx];
    qdot_ik[static_cast<Eigen::Index>(i)] = msg->velocity[idx];
  }

  const rclcpp::Time stamp(msg->header.stamp, RCL_ROS_TIME);
  if (stamp.nanoseconds() == 0)
  {
    RCLCPP_WARN_ONCE(
      get_node()->get_logger(),
      "ik_callback: empty header.stamp, using receive time (IK latency not compensated)");
  }
  const double stamp_s = (stamp.nanoseconds() == 0) ? get_node()->now().seconds() : stamp.seconds();

  controller_.push_ik_sample(q_ik, qdot_ik, stamp_s);
}

controller_interface::InterfaceConfiguration SafeJointController::command_interface_configuration()
const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;

  for (const auto & joint : active_joint_names_)
  {
    config.names.push_back(joint + "/" + hardware_interface::HW_IF_POSITION);
  }

  return config;
}

controller_interface::InterfaceConfiguration SafeJointController::state_interface_configuration()
const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;

  for (const auto & joint : state_joint_names_)
  {
    config.names.push_back(joint + "/" + hardware_interface::HW_IF_POSITION);
    config.names.push_back(joint + "/" + hardware_interface::HW_IF_VELOCITY);
  }

  return config;
}

// Claimed interfaces come in no guaranteed order; reorder them as Controller expects.
bool SafeJointController::order_interface_handles()
{
  auto node = get_node();

  cmd_position_handles_.clear();
  for (const auto & joint : active_joint_names_)
  {
    auto it = std::find_if(
      command_interfaces_.begin(), command_interfaces_.end(),
      [&](const auto & iface)
      {
        return iface.get_prefix_name() == joint &&
               iface.get_interface_name() == hardware_interface::HW_IF_POSITION;
      });

    if (it == command_interfaces_.end())
    {
      RCLCPP_ERROR(
        node->get_logger(), "order_interface_handles: missing position command interface for '%s'",
        joint.c_str());
      return false;
    }
    cmd_position_handles_.emplace_back(*it);
  }

  state_position_handles_.clear();
  state_velocity_handles_.clear();
  for (const auto & joint : state_joint_names_)
  {
    auto it_pos = std::find_if(
      state_interfaces_.begin(), state_interfaces_.end(),
      [&](const auto & iface)
      {
        return iface.get_prefix_name() == joint &&
               iface.get_interface_name() == hardware_interface::HW_IF_POSITION;
      });
    auto it_vel = std::find_if(
      state_interfaces_.begin(), state_interfaces_.end(),
      [&](const auto & iface)
      {
        return iface.get_prefix_name() == joint &&
               iface.get_interface_name() == hardware_interface::HW_IF_VELOCITY;
      });

    if (it_pos == state_interfaces_.end() || it_vel == state_interfaces_.end())
    {
      RCLCPP_ERROR(
        node->get_logger(), "order_interface_handles: missing state interface for '%s'",
        joint.c_str());
      return false;
    }
    state_position_handles_.emplace_back(*it_pos);
    state_velocity_handles_.emplace_back(*it_vel);
  }

  return true;
}

controller_interface::CallbackReturn SafeJointController::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  if (!order_interface_handles())
  {
    return controller_interface::CallbackReturn::ERROR;
  }

  // Drop stale command/IK target from a previous activation.
  try
  {
    controller_.reset();
  }
  catch (const std::exception & e)
  {
    RCLCPP_ERROR(get_node()->get_logger(), "on_activate: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }

  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn SafeJointController::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  cmd_position_handles_.clear();
  state_position_handles_.clear();
  state_velocity_handles_.clear();
  release_interfaces();

  return controller_interface::CallbackReturn::SUCCESS;
}

// RT loop: no allocation; Controller is configured since on_configure/on_activate succeeded.
controller_interface::return_type SafeJointController::update(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & period)
{
  for (size_t i = 0; i < state_joint_names_.size(); ++i)
  {
    positions_ros_rt_[static_cast<Eigen::Index>(i)] = state_position_handles_[i].get().get_value();
    velocities_ros_rt_[static_cast<Eigen::Index>(i)] =
      state_velocity_handles_[i].get().get_value();
  }

  if (!controller_.update_current_state(positions_ros_rt_, velocities_ros_rt_))
  {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "update: non-finite measured state (NaN/inf), no command written");
    return controller_interface::return_type::OK;
  }

  const rclcpp::Time now = get_node()->now();
  const Eigen::VectorXd & q_cmd = controller_.compute_command(now.seconds(), period.seconds());
  for (size_t i = 0; i < active_joint_names_.size(); ++i)
  {
    cmd_position_handles_[i].get().set_value(q_cmd[static_cast<Eigen::Index>(i)]);
  }
  if (rt_command_publisher_)
  {
    for (size_t i = 0; i < active_joint_names_.size(); ++i)
    {
      command_msg_.position[i] = q_cmd[static_cast<Eigen::Index>(i)];
    }
    // Same size every cycle: the copy into the publisher's message reuses its buffers, no
    // allocation; skipped (not blocking) if the publisher thread still holds the previous one.
    command_msg_.header.stamp = now;
    rt_command_publisher_->try_publish(command_msg_);
  }

  return controller_interface::return_type::OK;
}

}  // namespace safe_joint_controller

#include "pluginlib/class_list_macros.hpp"

PLUGINLIB_EXPORT_CLASS(safe_joint_controller::SafeJointController, controller_interface::ControllerInterface)
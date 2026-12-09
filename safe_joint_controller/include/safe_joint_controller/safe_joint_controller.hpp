#ifndef SAFE_JOINT_CONTROLLER__SAFE_JOINT_CONTROLLER_HPP_
#define SAFE_JOINT_CONTROLLER__SAFE_JOINT_CONTROLLER_HPP_

#include <memory>
#include <string>
#include <vector>

#include "safe_joint_controller/controller.hpp"

#include "controller_interface/controller_interface.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "realtime_tools/realtime_publisher.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/string.hpp"

namespace safe_joint_controller
{

class SafeJointController : public controller_interface::ControllerInterface
{
public:
  SafeJointController();

  controller_interface::CallbackReturn on_init() override;

  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  Controller controller_;

  std::vector<std::string> active_joint_names_;
  std::vector<std::string> passive_joint_names_;
  std::vector<std::string> state_joint_names_;  // active + passive
  std::string robot_description_topic_;
  std::string robot_description_semantic_topic_;
  std::string target_topic_;
  double robot_description_timeout_{10.0};

  std::string urdf_xml_;
  std::string srdf_xml_;

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr ik_subscription_;
  void ik_callback(const sensor_msgs::msg::JointState::SharedPtr msg);

  // Command written to the hardware each cycle, stamped at update (latency profiling, plotting).
  // Only created when the publish_command parameter is true.
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr command_publisher_;
  std::unique_ptr<realtime_tools::RealtimePublisher<sensor_msgs::msg::JointState>>
    rt_command_publisher_;
  sensor_msgs::msg::JointState command_msg_;  // preallocated in on_configure

  // Claimed handles, ordered as active_joint_names_ (command) / state_joint_names_ (state).
  std::vector<std::reference_wrapper<hardware_interface::LoanedCommandInterface>>
    cmd_position_handles_;
  std::vector<std::reference_wrapper<hardware_interface::LoanedStateInterface>>
    state_position_handles_;
  std::vector<std::reference_wrapper<hardware_interface::LoanedStateInterface>>
    state_velocity_handles_;

  bool fetch_robot_description();
  bool order_interface_handles();

  // Preallocated so update() does not allocate.
  Eigen::VectorXd positions_ros_rt_;
  Eigen::VectorXd velocities_ros_rt_;
};

}  // namespace safe_joint_controller

#endif  // SAFE_JOINT_CONTROLLER__SAFE_JOINT_CONTROLLER_HPP_
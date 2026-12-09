#include "safe_joint_controller/controller.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "pinocchio/parsers/urdf.hpp"
#include "pinocchio/parsers/srdf.hpp"
#include "pinocchio/algorithm/kinematics.hpp"
#include "pinocchio/algorithm/geometry.hpp"
#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/collision/broadphase-callbacks.hpp"

namespace safe_joint_controller
{

namespace
{

void resolve_joints(
  const pinocchio::Model & model,
  const std::vector<std::string> & names,
  std::vector<int> & idx_q,
  std::vector<int> & idx_v)
{
  idx_q.resize(names.size());
  idx_v.resize(names.size());

  for (size_t i = 0; i < names.size(); ++i)
  {
    if (!model.existJointName(names[i]))
    {
      throw std::runtime_error("joint '" + names[i] + "' not found in URDF model");
    }

    const auto & joint = model.joints[model.getJointId(names[i])];
    if (joint.nq() != 1 || joint.nv() != 1)
    {
      throw std::runtime_error(
        "joint '" + names[i] + "' unsupported (only revolute/prismatic, nq=nv=1)");
    }

    idx_q[i] = joint.idx_q();
    idx_v[i] = joint.idx_v();
  }
}

void ensure_unique(const std::vector<std::string> & names)
{
  std::set<std::string> seen;
  for (const auto & name : names)
  {
    if (!seen.insert(name).second)
    {
      throw std::invalid_argument("joint '" + name + "' listed more than once");
    }
  }
}

void pin_to_ros(const Eigen::VectorXd & pin, const std::vector<int> & idx, Eigen::VectorXd & ros)
{
  ros.resize(static_cast<Eigen::Index>(idx.size()));
  for (size_t i = 0; i < idx.size(); ++i)
  {
    ros[static_cast<Eigen::Index>(i)] = pin[idx[i]];
  }
}

void ros_to_pin(const Eigen::VectorXd & ros, const std::vector<int> & idx, Eigen::VectorXd & pin)
{
  for (size_t i = 0; i < idx.size(); ++i)
  {
    pin[idx[i]] = ros[static_cast<Eigen::Index>(i)];
  }
}

}  // namespace

void Controller::build_robot_model(const std::string & urdf_xml, const std::string & srdf_xml)
{
  if (urdf_xml.empty())
  {
    throw std::invalid_argument("build_robot_model: urdf_xml is empty");
  }

  try
  {
    pinocchio::urdf::buildModelFromXML(urdf_xml, model_);
    data_ = pinocchio::Data(model_);

    std::istringstream xml_stream(urdf_xml);
    pinocchio::urdf::buildGeom(
      model_, xml_stream, pinocchio::COLLISION, geom_model_, std::vector<std::string>{});
    geom_model_.addAllCollisionPairs();

    if (srdf_xml.empty())
    {
      // Unfiltered, adjacent links (touching at rest) keep the controller stuck in hold.
      // shortcut: only removes same-joint / direct parent-child pairs; provide an SRDF if
      // other false positives show up.
      for (std::size_t p = geom_model_.collisionPairs.size(); p-- > 0;)
      {
        const pinocchio::CollisionPair pair = geom_model_.collisionPairs[p];
        const auto j1 = geom_model_.geometryObjects[pair.first].parentJoint;
        const auto j2 = geom_model_.geometryObjects[pair.second].parentJoint;
        if (j1 == j2 || model_.parents[j1] == j2 || model_.parents[j2] == j1)
        {
          geom_model_.removeCollisionPair(pair);
        }
      }
      std::cerr << "[controller] No SRDF provided: only adjacent pairs removed ("
                << geom_model_.collisionPairs.size() << " pairs left)\n";
    }
    else
    {
      const size_t n_before = geom_model_.collisionPairs.size();
      pinocchio::srdf::removeCollisionPairsFromXML(model_, geom_model_, srdf_xml, false);
      std::cerr << "[controller] SRDF loaded: " << n_before << " -> "
                << geom_model_.collisionPairs.size() << " collision pairs\n";
    }

    geom_data_ = pinocchio::GeometryData(geom_model_);
    broadphase_manager_ = std::make_unique<BroadPhaseManager>(&model_, &geom_model_, &geom_data_);
  }
  catch (const std::exception & e)
  {
    throw std::runtime_error(std::string("build_robot_model: ") + e.what());
  }
}

void Controller::build_convert_table(
  const std::vector<std::string> & active_joint_names,
  const std::vector<std::string> & passive_joint_names)
{
  if (model_.njoints <= 1)
  {
    throw std::logic_error("build_convert_table: call build_robot_model() first");
  }
  if (active_joint_names.empty())
  {
    throw std::invalid_argument("build_convert_table: active_joint_names is empty");
  }

  active_joint_names_ = active_joint_names;
  state_joint_names_ = active_joint_names;
  state_joint_names_.insert(
    state_joint_names_.end(), passive_joint_names.begin(), passive_joint_names.end());

  ensure_unique(state_joint_names_);
  resolve_joints(model_, active_joint_names_, cmd_idx_q_, cmd_idx_v_);
  resolve_joints(model_, state_joint_names_, state_idx_q_, state_idx_v_);

  const std::set<std::string> tracked(state_joint_names_.begin(), state_joint_names_.end());
  for (pinocchio::JointIndex jid = 1; jid < static_cast<pinocchio::JointIndex>(model_.njoints);
       ++jid)
  {
    if (model_.joints[jid].nq() > 0 && tracked.count(model_.names[jid]) == 0)
    {
      std::cerr << "[controller] WARNING: joint '" << model_.names[jid]
                << "' not tracked, assumed at neutral configuration for collisions\n";
    }
  }

  validate_joint_limits();

  active_mask_ = Eigen::VectorXd::Zero(model_.nv);
  ros_to_pin(Eigen::VectorXd::Ones(n_active()), cmd_idx_v_, active_mask_);

  q_current_ = pinocchio::neutral(model_);
  last_safe_command_ = q_current_;
  last_dq_ = Eigen::VectorXd::Zero(model_.nv);
  offset0_ = Eigen::VectorXd::Zero(model_.nv);
  command_ros_ = Eigen::VectorXd::Zero(n_active());
  has_safe_command_ = false;
  hold_q_ = q_current_;
  holding_ = false;
  last_stamp_ = -1.0;
  ik_stale_ = false;
}

void Controller::validate_joint_limits() const
{
  for (size_t i = 0; i < cmd_idx_q_.size(); ++i)
  {
    const double q_min = model_.lowerPositionLimit[cmd_idx_q_[i]];
    const double q_max = model_.upperPositionLimit[cmd_idx_q_[i]];
    const double v_max = model_.velocityLimit[cmd_idx_v_[i]];

    const bool valid = std::isfinite(q_min) && std::isfinite(q_max) &&
                       q_min + 2.0 * joint_limit_margin_ < q_max && std::isfinite(v_max) &&
                       v_max > 0.0;
    if (!valid)
    {
      throw std::runtime_error(
        "build_convert_table: invalid URDF limits for '" + active_joint_names_[i] + "'");
    }
  }
}

void Controller::set_safety_parameters(
  int col_checking_horizon_steps,
  double col_checking_horizon_time,
  double control_period,
  double ik_timeout,
  double ik_period,
  double collision_margin,
  double joint_limit_margin)
{
  if (col_checking_horizon_steps < 1 || !(col_checking_horizon_time >= 0.0) ||
      !(control_period > 0.0) || !(collision_margin >= 0.0) || !(joint_limit_margin >= 0.0))
  {
    throw std::invalid_argument(
      "set_safety_parameters: horizon_steps >= 1, control_period > 0, "
      "horizon_time/margins >= 0 required");
  }

  col_checking_horizon_steps_ = col_checking_horizon_steps;
  col_checking_horizon_time_ = col_checking_horizon_time;
  control_period_ = control_period;
  ik_timeout_ = ik_timeout;
  ik_period_ = ik_period;
  joint_limit_margin_ = joint_limit_margin;
  validate_joint_limits();

  for (auto & request : geom_data_.collisionRequests)
  {
    request.security_margin = collision_margin;
  }

  configured_ = true;
}

void Controller::set_max_delta_per_joint(const std::vector<double> & max_delta_per_joint)
{
  if (!max_delta_per_joint.empty() &&
      max_delta_per_joint.size() != static_cast<size_t>(n_active()))
  {
    throw std::invalid_argument(
      "set_max_delta_per_joint: size " + std::to_string(max_delta_per_joint.size()) +
      " != number of active joints " + std::to_string(n_active()));
  }
  for (const double d : max_delta_per_joint)
  {
    if (!(d > 0.0) || !std::isfinite(d))
    {
      throw std::invalid_argument("set_max_delta_per_joint: values must be finite and > 0");
    }
  }
  max_delta_per_joint_ = max_delta_per_joint;
}

void Controller::set_max_accel(const std::vector<double> & max_accel)
{
  if (max_accel.size() != cmd_idx_v_.size())
  {
    throw std::invalid_argument(
      "set_max_accel: size " + std::to_string(max_accel.size()) +
      " != nv of the active joints " + std::to_string(cmd_idx_v_.size()));
  }
  for (const double a : max_accel)
  {
    if (!(a > 0.0) || !std::isfinite(a))
    {
      throw std::invalid_argument("set_max_accel: values must be finite and > 0");
    }
  }
  max_accel_ = max_accel;
}

void Controller::push_ik_sample(
  const Eigen::VectorXd & q_ik, const Eigen::VectorXd & qdot_ik, double stamp)
{
  if (!configured_)
  {
    throw std::logic_error("push_ik_sample: controller not configured yet");
  }
  if (q_ik.size() != n_active() || qdot_ik.size() != n_active())
  {
    std::cerr << "[controller] push_ik_sample: wrong size (expected " << n_active()
              << "), sample ignored\n";
    return;
  }
  if (!q_ik.allFinite() || !qdot_ik.allFinite())
  {
    std::cerr << "[controller] push_ik_sample: non-finite values (NaN/inf), sample ignored\n";
    return;
  }

  IkSample sample;
  sample.stamp = stamp;
  sample.q = pinocchio::neutral(model_);
  sample.v = Eigen::VectorXd::Zero(model_.nv);
  ros_to_pin(q_ik, cmd_idx_q_, sample.q);
  ros_to_pin(qdot_ik, cmd_idx_v_, sample.v);
  sample.valid = true;
  ik_sample_buffer_.writeFromNonRT(sample);
}

void Controller::reset()
{
  if (!configured_)
  {
    throw std::logic_error("reset: controller not configured yet");
  }

  has_safe_command_ = false;
  holding_ = false;
  offset0_.setZero();
  last_stamp_ = -1.0;
  ik_stale_ = false;
  ik_sample_buffer_.writeFromNonRT(IkSample{});
}

bool Controller::update_current_state(
  const Eigen::VectorXd & positions_ros, const Eigen::VectorXd & velocities_ros)
{
  if (!configured_)
  {
    throw std::logic_error("update_current_state: controller not configured yet");
  }

  const auto n_state = static_cast<Eigen::Index>(state_joint_names_.size());
  if (positions_ros.size() != n_state || velocities_ros.size() != n_state)
  {
    throw std::invalid_argument(
      "update_current_state: positions_ros/velocities_ros must have size " +
      std::to_string(n_state));
  }

  if (!positions_ros.allFinite() || !velocities_ros.allFinite())
  {
    return false;
  }

  ros_to_pin(positions_ros, state_idx_q_, q_current_);

  if (!has_safe_command_)
  {
    last_safe_command_ = q_current_;
    last_dq_.setZero();
    has_safe_command_ = true;
  }
  return true;
}

bool Controller::check_limits(const Eigen::VectorXd & q, const Eigen::VectorXd & v) const
{
  for (size_t i = 0; i < cmd_idx_q_.size(); ++i)
  {
    const int iq = cmd_idx_q_[i];
    const int iv = cmd_idx_v_[i];
    const double q_min = model_.lowerPositionLimit[iq] + joint_limit_margin_;
    const double q_max = model_.upperPositionLimit[iq] - joint_limit_margin_;

    const bool inside = q[iq] >= q_min && q[iq] <= q_max;
    const bool moving_inward = (q[iq] < q_min && q[iq] >= q_current_[iq]) ||
                               (q[iq] > q_max && q[iq] <= q_current_[iq]);
    const bool q_ok = inside || moving_inward;
    const bool v_ok = std::abs(v[iv]) <= model_.velocityLimit[iv];
    if (!q_ok || !v_ok)
    {
      if (holding_)
      {
        return false;  // already reported: no I/O every cycle in the RT loop
      }
      std::cerr << "[controller] Joint limit exceeded on '" << active_joint_names_[i]
                << "': q=" << q[iq] << " [" << q_min << ", " << q_max
                << "], |v|=" << std::abs(v[iv]) << " (max " << model_.velocityLimit[iv]
                << ")\n";
      return false;
    }
  }
  return true;
}

bool Controller::check_horizon(const Eigen::VectorXd & q_cmd)
{
  const Eigen::VectorXd v_cmd =
    pinocchio::difference(model_, last_safe_command_, q_cmd).cwiseProduct(active_mask_) /
    control_period_;
  if (!check_limits(q_cmd, v_cmd))
  {
    return false;
  }

  const double step_time = col_checking_horizon_time_ / col_checking_horizon_steps_;
  for (int k = 0; k <= col_checking_horizon_steps_; ++k)
  {
    const Eigen::VectorXd q_step = pinocchio::integrate(model_, q_cmd, v_cmd * (k * step_time));

    pinocchio::forwardKinematics(model_, data_, q_step);
    pinocchio::updateGeometryPlacements(model_, data_, geom_model_, geom_data_);
    broadphase_manager_->update(&geom_data_);

    pinocchio::CollisionCallBackDefault callback(geom_model_, geom_data_, true);
    broadphase_manager_->collide(&callback);

    if (!callback.collision)
    {
      continue;
    }
    if (holding_)
    {
      return false;  // already reported: no I/O every cycle in the RT loop
    }

    std::ostringstream oss;
    oss << "[controller] Collision detected at horizon step " << k << ":";
    for (size_t p = 0; p < geom_model_.collisionPairs.size(); ++p)
    {
      if (geom_data_.collisionResults[p].isCollision())
      {
        const auto & pair = geom_model_.collisionPairs[p];
        oss << " [" << geom_model_.geometryObjects[pair.first].name << " <-> "
            << geom_model_.geometryObjects[pair.second].name << "]";
      }
    }
    std::cerr << oss.str() << "\n";
    return false;
  }

  return true;
}

// Clamps the step from last_safe_command_ to move toward the target instead of rejecting it.
// 0.9 factor on the URDF velocity so check_limits() does not reject a clamped step by rounding.
Eigen::VectorXd Controller::limit_step(const Eigen::VectorXd & q_desired) const
{
  // Active joints from the last safe command, passive ones from measurement: otherwise collision
  // checking would see the other arm (driven by another controller) frozen at its initial pose.
  const Eigen::VectorXd base = pinocchio::integrate(
    model_, q_current_,
    pinocchio::difference(model_, q_current_, last_safe_command_).cwiseProduct(active_mask_));
  Eigen::VectorXd dq =
    pinocchio::difference(model_, base, q_desired).cwiseProduct(active_mask_);

  for (size_t i = 0; i < cmd_idx_v_.size(); ++i)
  {
    const int iv = cmd_idx_v_[i];
    double max_step = 0.9 * model_.velocityLimit[iv] * control_period_;
    if (!max_delta_per_joint_.empty())
    {
      max_step = std::min(max_step, max_delta_per_joint_[i]);
    }
    dq[iv] = std::clamp(dq[iv], -max_step, max_step);
    // const double max_ddq = max_accel_[i] * control_period_ * control_period_;
    // dq[iv] = std::clamp(dq[iv], last_dq_[iv] - max_ddq, last_dq_[iv] + max_ddq);
  }

  return pinocchio::integrate(model_, base, dq);
}

Eigen::VectorXd Controller::extrapolate(const IkSample & sample, double elapsed) const
{
  const Eigen::VectorXd q = pinocchio::integrate(model_, sample.q, sample.v * elapsed);
  const Eigen::VectorXd dq =
    pinocchio::difference(model_, q_current_, q).cwiseProduct(active_mask_);
  return pinocchio::integrate(model_, q_current_, dq);
}

Eigen::VectorXd Controller::compute_ik_target(const IkSample & sample, double now)
{
  const double age = now - sample.stamp;

  double horizon = (ik_period_ > 0.0) ? 1.5 * ik_period_ : ik_timeout_;
  if (ik_timeout_ > 0.0)
  {
    horizon = std::min(horizon, ik_timeout_);
  }

  const bool stale = (ik_timeout_ > 0.0) && (age >= ik_timeout_);
  if (stale && !ik_stale_)
  {
    std::cerr << "[controller] IK sample stale (" << age << "s), extrapolation frozen\n";
  }
  ik_stale_ = stale;

  // The sample is held for one ik_period before extrapolating: the command interpolates between the
  // last two samples (+ik_period of lag, measured 20 ms) but stays smooth. Extrapolating from the
  // stamp (elapsed = age) was tried: only ~4 ms gained on the real robot and a visibly noisier
  // command (the IK velocity, a finite difference of the tracked pose, carries its jitter).
  const double elapsed = (ik_period_ > 0.0)
                           ? std::clamp(age - ik_period_, 0.0, std::max(0.0, horizon - ik_period_))
                           : std::clamp(age, 0.0, horizon);
  const Eigen::VectorXd q_extrap = extrapolate(sample, elapsed);

  if (sample.stamp != last_stamp_)
  {
    last_stamp_ = sample.stamp;
    offset0_ =
      pinocchio::difference(model_, q_extrap, last_safe_command_).cwiseProduct(active_mask_);
  }

  const double w = (ik_period_ > 0.0) ? std::clamp(1.0 - age / ik_period_, 0.0, 1.0) : 0.0;
  return pinocchio::integrate(model_, q_extrap, w * offset0_);
}

const Eigen::VectorXd & Controller::compute_command(double now, double dt)
{
  // Actual controller_manager period; the control_period parameter is only a fallback for invalid dt.
  if (dt > 0.0 && std::isfinite(dt))
  {
    control_period_ = dt;
  }

  if (!configured_)
  {
    throw std::logic_error("compute_command: controller not configured yet");
  }
  if (!has_safe_command_)
  {
    throw std::logic_error("compute_command: call update_current_state() first");
  }

  const IkSample * sample = ik_sample_buffer_.readFromRT();

  Eigen::VectorXd q_desired = q_current_;
  if (sample != nullptr && sample->valid)
  {
    q_desired = compute_ik_target(*sample, now);
  }
  else
  {
    offset0_.setZero();
    ik_stale_ = false;
  }

  if (q_desired.allFinite())
  {
    q_desired = limit_step(q_desired);
  }

  if (q_desired.allFinite() && check_horizon(q_desired))
  {
    last_dq_ =
      pinocchio::difference(model_, last_safe_command_, q_desired).cwiseProduct(active_mask_);
    last_safe_command_ = q_desired;
    holding_ = false;
  }
  else
  {
    if (!holding_)
    {
      std::cerr << "[controller] Unsafe command detected, holding last safe command\n";
      // Last validated command, not the measured state: with servoj lookahead the measurement lags
      // the command, so holding q_current_ would make the arm jump backward.
      hold_q_ = last_safe_command_;
      holding_ = true;
    }
    last_safe_command_ = hold_q_;
    last_dq_.setZero();  // robot held still
    last_stamp_ = -1.0;
  }

  pin_to_ros(last_safe_command_, cmd_idx_q_, command_ros_);
  return command_ros_;
}

}  // namespace safe_joint_controller

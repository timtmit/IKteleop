#ifndef SAFE_JOINT_CONTROLLER__CONTROLLER_HPP_
#define SAFE_JOINT_CONTROLLER__CONTROLLER_HPP_

#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "realtime_tools/realtime_buffer.hpp"

#include "pinocchio/multibody/model.hpp"
#include "pinocchio/multibody/data.hpp"
#include "pinocchio/multibody/geometry.hpp"
#include "pinocchio/collision/broadphase-manager.hpp"
#include "coal/broadphase/broadphase_dynamic_AABB_tree.h"

namespace safe_joint_controller
{

using BroadPhaseManager =
  pinocchio::BroadPhaseManagerTpl<coal::DynamicAABBTreeCollisionManager>;

class Controller
{
public:
  void build_robot_model(const std::string & urdf_xml, const std::string & srdf_xml);

  void build_convert_table(
    const std::vector<std::string> & active_joint_names,
    const std::vector<std::string> & passive_joint_names);

  void set_safety_parameters(
    int col_checking_horizon_steps,
    double col_checking_horizon_time,
    double control_period,
    double ik_timeout,
    double ik_period,
    double collision_margin,
    double joint_limit_margin);

  // Max step per active joint, in rad/cycle (not rad/s), ordered as active_joint_names.
  // Empty: only the URDF velocity limit bounds the step.
  void set_max_delta_per_joint(const std::vector<double> & max_delta_per_joint);

  // Max acceleration (rad/s²) per velocity DoF of the active joints, ordered as active_joint_names:
  // avoids velocity jumps. Required: any other size (empty included) is an error.
  void set_max_accel(const std::vector<double> & max_accel);

  void push_ik_sample(
    const Eigen::VectorXd & q_ik, const Eigen::VectorXd & qdot_ik, double stamp);

  bool update_current_state(
    const Eigen::VectorXd & positions_ros, const Eigen::VectorXd & velocities_ros);

  void reset();

  // dt: actual cycle period (s), overrides control_period when > 0.
  const Eigen::VectorXd & compute_command(double now, double dt);

private:
  struct IkSample
  {
    double stamp{0.0};
    Eigen::VectorXd q;
    Eigen::VectorXd v;
    bool valid{false};
  };

  Eigen::Index n_active() const
  {
    return static_cast<Eigen::Index>(active_joint_names_.size());
  }

  void validate_joint_limits() const;
  Eigen::VectorXd compute_ik_target(const IkSample & sample, double now);
  Eigen::VectorXd extrapolate(const IkSample & sample, double elapsed) const;
  bool check_limits(const Eigen::VectorXd & q, const Eigen::VectorXd & v) const;
  bool check_horizon(const Eigen::VectorXd & q_cmd);
  Eigen::VectorXd limit_step(const Eigen::VectorXd & q_desired) const;

  int col_checking_horizon_steps_{5};
  double col_checking_horizon_time_{0.15};
  double control_period_{0.008};
  double ik_timeout_{0.1};
  double ik_period_{1.0 / 60.0};
  double joint_limit_margin_{0.0};
  std::vector<double> max_delta_per_joint_;
  std::vector<double> max_accel_;
  bool configured_{false};

  pinocchio::Model model_;
  pinocchio::Data data_;
  pinocchio::GeometryModel geom_model_;
  pinocchio::GeometryData geom_data_;
  std::unique_ptr<BroadPhaseManager> broadphase_manager_;

  std::vector<std::string> active_joint_names_;
  std::vector<int> cmd_idx_q_;
  std::vector<int> cmd_idx_v_;

  std::vector<std::string> state_joint_names_;
  std::vector<int> state_idx_q_;
  std::vector<int> state_idx_v_;

  Eigen::VectorXd active_mask_;

  Eigen::VectorXd q_current_;
  Eigen::VectorXd last_safe_command_;
  Eigen::VectorXd last_dq_;  // last commanded step (nv), bounds the step change in limit_step
  Eigen::VectorXd command_ros_;
  bool has_safe_command_{false};

  Eigen::VectorXd hold_q_;
  bool holding_{false};

  realtime_tools::RealtimeBuffer<IkSample> ik_sample_buffer_;
  Eigen::VectorXd offset0_;
  double last_stamp_{-1.0};
  bool ik_stale_{false};
};

}  // namespace safe_joint_controller

#endif  // SAFE_JOINT_CONTROLLER__CONTROLLER_HPP_

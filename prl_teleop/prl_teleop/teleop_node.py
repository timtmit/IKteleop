from __future__ import annotations

import pinocchio as pin
import rclpy
import numpy as np
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
import time

from sensor_msgs.msg import JointState, Joy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import SetParametersResult
from std_msgs.msg import String

from .anchor_manager import AnchorManager
from .pink_solver import PinkIKSolver
from .robot_model import RobotModel
from .pose_target import OneEuroPoseFilter, PoseTarget

class PrlTeleopNode(Node):
    def __init__(self):
        super().__init__("prl_teleop_node")

        self.declare_parameter("arm_names", ["arm"])  # e.g. ["left", "right"] for a bimanual setup
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("output_topic", "/controller/target")
        self.declare_parameter("target_timeout", 0.2)
        # Model is pulled live off this topic instead of a file on disk, so it always matches
        # whatever robot_state_publisher is actually running.
        self.declare_parameter("robot_description_topic", "/robot_description")
        # IK collision avoidance (Pink self-collision barrier on a primitive model built from URDF + SRDF).
        # The C++ controller's mesh check stays the safety net; this makes the arm slide along obstacles.
        # shortcut: joints without an ee task (e.g. the other arm) stay where they were at the last sync in the
        # IK model, so the barrier avoids that pose, not the live one; feed q_measured into them if both arms move.
        self.declare_parameter("robot_description_semantic_topic", "/robot_srdf_description")
        self.declare_parameter("collision_avoidance", True)
        self.declare_parameter("collision_margin", 0.01)  # m, clearance kept around the fitted shapes
        # Max |q_ik - q_measured| (rad) before the IK is re-synced to the robot and the clutch re-anchored.
        self.declare_parameter("resync_threshold", 0.3)
        # Fraction of the end-effector error the IK closes per tick (1 = jump to target).
        # < 1 low-passes the Quest tracking noise: time constant ~ dt / ik_gain (0.3 @ 50 Hz ~ 70 ms).
        self.declare_parameter("ik_gain", 1.0)  # the One Euro filter below does the smoothing
        # Joint speed cap (rad/s) for the IK, 1.57 = 50% of the UR5 URDF limit (pi). Keep it <= the
        # controller's rate limit (max_delta_per_joint * update_rate, 2.0 rad/s at 0.016 * 125 Hz): the IK
        # then never outruns the robot, so fast hand moves slow the robot down instead of triggering a re-sync.
        self.declare_parameter("max_joint_velocity", 1.57)
        # Damped least squares: higher = calmer near singularities, slightly less accurate everywhere.
        self.declare_parameter("ik_damping", 1e-2)
        # One Euro filter on the controller pose: cutoff = min_cutoff + beta * hand speed.
        # Jitter at rest -> lower min_cutoff. Lag on fast moves -> raise beta.
        self.declare_parameter("pose_filter", True)
        self.declare_parameter("filter_min_cutoff", 1.0)  # Hz
        self.declare_parameter("filter_beta_pos", 20.0)  # Hz per m/s
        self.declare_parameter("filter_beta_rot", 5.0)  # Hz per rad/s
        self.declare_parameter("filter_d_cutoff", 1.0)  # Hz, smoothing of the speed estimate (higher = opens faster, noisier)
        # Dead-man: tracking only while this Joy button is held (4 = grip in oculus_broadcaster, 3 = index trigger).
        self.declare_parameter("deadman_button", 4)
        # Translation scale stepped live from the controller (right Joy: 0 = A, 1 = B); rotation scale follows
        # in proportion (rotation_scale / position_scale ratio kept).
        self.declare_parameter("scale_down_button", 0)
        self.declare_parameter("scale_up_button", 1)
        self.declare_parameter("scale_step", 0.25)
        self.declare_parameter("scale_max", 2.0)  # min is one step

        arm_names = list(self.get_parameter("arm_names").value)
        self._dt = 1.0 / float(self.get_parameter("rate_hz").value)
        self._target_timeout = float(self.get_parameter("target_timeout").value)
        self._resync_threshold = float(self.get_parameter("resync_threshold").value)
        self._ik_gain = float(self.get_parameter("ik_gain").value)
        self._max_joint_velocity = float(self.get_parameter("max_joint_velocity").value)
        self._ik_damping = float(self.get_parameter("ik_damping").value)
        self._collision_avoidance = bool(self.get_parameter("collision_avoidance").value)
        self._collision_margin = float(self.get_parameter("collision_margin").value)
        if not self._collision_margin >= 0.0:
            raise ValueError(f"collision_margin must be >= 0, got {self._collision_margin}")
        self._urdf_xml: str | None = None
        self._srdf_xml: str | None = None
        if not self._ik_damping >= 0.0:
            raise ValueError(f"ik_damping must be >= 0, got {self._ik_damping}")
        if not self._max_joint_velocity > 0.0:
            raise ValueError(f"max_joint_velocity must be > 0, got {self._max_joint_velocity}")
        if not 0.0 < self._ik_gain <= 1.0:
            raise ValueError(f"ik_gain must be in (0, 1], got {self._ik_gain}")
        self._q_measured = None
        self._deadman_button = int(self.get_parameter("deadman_button").value)
        self._scale_buttons = (int(self.get_parameter("scale_down_button").value), int(self.get_parameter("scale_up_button").value))
        self._scale_step = float(self.get_parameter("scale_step").value)
        self._scale_max = float(self.get_parameter("scale_max").value)
        if not 0.0 < self._scale_step <= self._scale_max:
            raise ValueError(f"need 0 < scale_step <= scale_max, got {self._scale_step}, {self._scale_max}")

        # Per-arm params declared once arm_names is known: ee_frame.<arm> (required),
        # target_topic.<arm> (PoseStamped) and joy_topic.<arm> (Joy).
        ee_frames: dict[str, str] = {}
        target_topics: dict[str, str] = {}
        joy_topics: dict[str, str] = {}
        for arm in arm_names:
            self.declare_parameter(f"ee_frame.{arm}", "")
            self.declare_parameter(f"target_topic.{arm}", f"/teleop/target_pose/{arm}")
            self.declare_parameter(f"joy_topic.{arm}", f"/teleop/joy/{arm}")
            joy_topics[arm] = str(self.get_parameter(f"joy_topic.{arm}").value)
            frame = str(self.get_parameter(f"ee_frame.{arm}").value)
            if not frame:
                raise ValueError(f"param 'ee_frame.{arm}' is required")
            ee_frames[arm] = frame
            target_topics[arm] = str(self.get_parameter(f"target_topic.{arm}").value)

        self._arm_names = arm_names
        self._ee_frames = ee_frames

        self.robot: RobotModel | None = None
        self.solver: PinkIKSolver | None = None
        self._synced = False

        def make_filter():
            if not bool(self.get_parameter("pose_filter").value):
                return None
            return OneEuroPoseFilter(
                float(self.get_parameter("filter_min_cutoff").value),
                float(self.get_parameter("filter_beta_pos").value),
                float(self.get_parameter("filter_beta_rot").value),
                float(self.get_parameter("filter_d_cutoff").value),
            )

        self.targets: dict[str, PoseTarget] = {arm: PoseTarget(make_filter()) for arm in arm_names}
        self._deadman_stamp: dict[str, float] = {arm: float("-inf") for arm in arm_names}  # last "held" Joy
        self._scale_pressed: dict[str, tuple[bool, bool]] = {arm: (False, False) for arm in arm_names}
        self.add_on_set_parameters_callback(self._on_set_filter_params)  # live tuning: ros2 param set
        
        # Quest -> robot axes, row-major: d_robot = align_matrix @ d_quest.
        # Default (calibrate_axes, snapped to the nearest Quest axes): x_robot = -z_quest,
        # y_robot = -x_quest, z_robot = +y_quest. Re-run calibrate_axes if the Quest origin is recentered.
        self.declare_parameter("align_matrix", [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.declare_parameter("position_scale", 1.0)  # robot displacement = scale * hand displacement
        self.declare_parameter("rotation_scale", 1.5)  # robot rotation angle = scale * hand rotation angle
        align = np.array(self.get_parameter("align_matrix").value, dtype=float).reshape(3, 3)
        if not np.allclose(align @ align.T, np.eye(3), atol=1e-6):
            raise ValueError(f"align_matrix must be orthonormal (a signed axis permutation), got\n{align}")
        position_scale = float(self.get_parameter("position_scale").value)
        rotation_scale = float(self.get_parameter("rotation_scale").value)
        if not position_scale > 0.0:
            raise ValueError(f"position_scale must be > 0, got {position_scale}")
        self._rot_per_pos = rotation_scale / position_scale
        self.clutches: dict[str, AnchorManager] = {
            arm: AnchorManager(position_scale=position_scale, align_matrix=align, rotation_scale=rotation_scale)
            for arm in arm_names
        }

        qos_fast = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        qos_js = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        qos_latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )

        robot_description_topic = str(self.get_parameter("robot_description_topic").value)
        self.robot_description_sub = self.create_subscription(String, robot_description_topic, self._on_robot_description, qos_latched)
        if self._collision_avoidance:
            srdf_topic = str(self.get_parameter("robot_description_semantic_topic").value)
            self.robot_description_semantic_sub = self.create_subscription(
                String, srdf_topic, self._on_robot_description_semantic, qos_latched
            )

        for arm, topic in target_topics.items():
            self.create_subscription(
                PoseStamped, topic, lambda msg, arm=arm: self._on_target_pose(arm, msg), qos_fast
            )
        for arm, topic in joy_topics.items():
            self.create_subscription(Joy, topic, lambda msg, arm=arm: self._on_joy(arm, msg), qos_fast)
        self.create_subscription(
            JointState, str(self.get_parameter("joint_states_topic").value), self._on_joint_states, qos_js
        )
        self._pub = self.create_publisher(JointState, str(self.get_parameter("output_topic").value), 10)

        self.create_timer(self._dt, self._tick)
        self.get_logger().info(
            f"pink_ik_node up ({arm_names}), waiting for URDF on '{robot_description_topic}'..."
        )

    def _on_robot_description(self, msg: String) -> None:
        if self.robot is not None:
            return
        self._urdf_xml = msg.data
        self.robot = RobotModel(msg.data, self._ee_frames)
        # Read by PinkIKSolver (velocity cap) when it is built, so cap it before.
        self.robot.model.velocityLimit = np.minimum(self.robot.model.velocityLimit, self._max_joint_velocity)
        self.solver = PinkIKSolver(self.robot, gain=self._ik_gain, damping=self._ik_damping)
        self._synced = False
        self.get_logger().info(
            f"model built ({self._arm_names}, {len(self.robot.joint_names)} joints) - "
            "waiting for a full /joint_states to sync..."
        )
        if self._collision_avoidance and self._srdf_xml is None:
            self.get_logger().warn("no SRDF yet: IK runs WITHOUT collision avoidance until one is received")
        self._enable_collision_avoidance()

    def _on_robot_description_semantic(self, msg: String) -> None:
        if self._srdf_xml is not None:
            return
        self._srdf_xml = msg.data
        self._enable_collision_avoidance()

    def _enable_collision_avoidance(self) -> None:
        if self.solver is None or self._srdf_xml is None or self.solver.barriers:
            return
        disabled = self.robot.build_collision_model(self._urdf_xml, self._srdf_xml, self._collision_margin)
        self.solver.enable_collision_avoidance(self._collision_margin)
        self.get_logger().info(
            f"IK collision avoidance on: {len(self.robot.collision_model.collisionPairs)} pairs, "
            f"margin {self._collision_margin:.3f} m; disabled as always within margin: {disabled}"
        )

    def _on_target_pose(self, arm: str, msg: PoseStamped) -> None:
        if not self.targets[arm].set_pose(msg.pose):
            self.get_logger().warn(
                f"{arm}: invalid controller orientation (not tracked?), pose ignored",
                throttle_duration_sec=1.0,
            )

    def _on_joy(self, arm: str, msg: Joy) -> None:
        b = self._deadman_button
        if b < len(msg.buttons) and msg.buttons[b]:
            self._deadman_stamp[arm] = time.monotonic()

        pressed = tuple(i < len(msg.buttons) and bool(msg.buttons[i]) for i in self._scale_buttons)
        was = self._scale_pressed[arm]
        self._scale_pressed[arm] = pressed
        step = (pressed[1] and not was[1]) - (pressed[0] and not was[0])  # rising edges only: one step per press
        if step:
            tracker = self.clutches[arm]
            old = tracker.position_scale
            new = float(np.clip(round((old + step * self._scale_step) / self._scale_step) * self._scale_step,
                                self._scale_step, self._scale_max))
            rot = new * self._rot_per_pos
            if new != old:
                tracker.set_scales(new, rot, self.targets[arm].get()[0])
            self.get_logger().info(f"{arm}: position_scale = {new:.2f}, rotation_scale = {rot:.2f}")

    def _deadman_held(self, arm: str) -> bool:
        # Held only if a recent Joy says so: a dead broadcaster/topic counts as released.
        return time.monotonic() - self._deadman_stamp[arm] <= self._target_timeout

    _FILTER_ATTRS = {
        "filter_min_cutoff": "min_cutoff",
        "filter_beta_pos": "beta_pos",
        "filter_beta_rot": "beta_rot",
        "filter_d_cutoff": "d_cutoff",
    }

    def _on_set_filter_params(self, params) -> SetParametersResult:
        """Apply filter gains live to the running filters."""
        updates = {}
        for p in params:
            if p.name not in self._FILTER_ATTRS:
                continue
            value = float(p.value)
            if not np.isfinite(value) or value < 0.0 or (p.name.endswith("cutoff") and value == 0.0):
                return SetParametersResult(successful=False, reason=f"{p.name} must be finite and > 0 (beta >= 0)")
            updates[self._FILTER_ATTRS[p.name]] = value
        for target in self.targets.values():
            if target._filter is not None:
                for attr, value in updates.items():
                    setattr(target._filter, attr, value)
        if updates:
            self.get_logger().info(f"filter updated: {updates}")
        return SetParametersResult(successful=True)

    def _on_joint_states(self, msg: JointState) -> None:
        """Keeps the latest measured configuration; the first full one syncs the IK to the real robot."""
        if self.robot is None:
            return
        by_name = dict(zip(msg.name, msg.position))
        missing = [j for j in self.robot.joint_names if j not in by_name]
        if missing:
            if not self._synced:
                self.get_logger().warn(
                    f"joint_states missing {missing}, cannot sync IK", throttle_duration_sec=5.0
                )
            return
        q = self.robot.neutral()
        for name in self.robot.joint_names:
            q[self.robot.idx_q(name)] = by_name[name]
        self._q_measured = q
        if not self._synced:
            self.solver.reset_to(q)
            self._synced = True
            self.get_logger().info("synced to measured joint state, IK ticks starting")

    def _resync_if_diverged(self) -> None:
        """The IK integrates open-loop: if the robot didn't follow (hold, rate limit, reactivation),
        re-sync it to the measured state and re-anchor the clutches, so the robot never races to
        catch up with a target it fell behind."""
        q_meas = self._q_measured
        err = np.max(np.abs(pin.difference(self.robot.model, self.solver.q, q_meas)))
        if err <= self._resync_threshold:
            return
        self.get_logger().warn(
            f"IK diverged from robot ({err:.2f} rad) -> re-sync + clutch re-anchor",
            throttle_duration_sec=1.0,
        )
        self.solver.reset_to(q_meas)
        for arm, tracker in self.clutches.items():
            ee = self.robot.forward_kinematics(self.solver.q, arm)
            controller_pose, _ = self.targets[arm].get()
            if tracker.engaged and controller_pose is not None:
                tracker.engage(controller_pose, ee)
            else:
                tracker.hold(ee)

    def _tick(self) -> None:
        if self.robot is None or not self._synced:
            return
        self._resync_if_diverged()

        poses: dict[str, pin.SE3] = {}
        for arm in self._arm_names:
            controller_pose, age = self.targets[arm].get()
            tracker = self.clutches[arm]

            if not tracker.has_target:
                tracker.hold(self.robot.forward_kinematics(self.solver.q, arm))

            held = self._deadman_held(arm)
            if held and not tracker.engaged and controller_pose is not None:
                # Re-anchor on every press: the robot never jumps to where the hand went while released.
                tracker.engage(controller_pose, self.robot.forward_kinematics(self.solver.q, arm))
                self.get_logger().info(f"{arm}: dead-man pressed -> tracking")
            elif not held and tracker.engaged:
                tracker.disengage()
                self.get_logger().info(f"{arm}: dead-man released -> holding pose")

            if tracker.engaged and age > self._target_timeout:
                self.get_logger().warn(
                    f"target pose ({arm}) stale ({age:.2f}s) -> tracking last sample",
                    throttle_duration_sec=1.0,
                )
            poses[arm] = tracker.compute_target(controller_pose if tracker.engaged else None)

        try:
            q_next, qdot = self.solver.solve(poses, self._dt)
        except Exception as exc:
            self.get_logger().warn(f"IK solve failed, holding last command: {exc}", throttle_duration_sec=1.0)
            return

        q_by_name = self.robot.positions_by_name(q_next)
        v_by_name = self.robot.velocities_by_name(qdot)

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.robot.joint_names
        msg.position = [q_by_name[n] for n in self.robot.joint_names]
        msg.velocity = [v_by_name[n] for n in self.robot.joint_names]
        self._pub.publish(msg)


def main():
    rclpy.init()
    node = None
    try:
        node = PrlTeleopNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
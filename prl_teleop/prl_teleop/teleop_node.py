from __future__ import annotations

import os
import sys
import time

import numpy as np
import pinocchio as pin
import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import GripperCommand
from geometry_msgs.msg import PoseStamped, TwistStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import String

from .anchor_manager import AnchorManager
from .pink_solver import PinkIKSolver
from .pose_target import OneEuroPoseFilter, PoseTarget
from .robot_model import RobotModel

# Setup-dependent values (topics, frames, scales, filter gains) are in config/teleop.yaml.
RATE_HZ = 50.0
TARGET_TIMEOUT = 0.2        # s, older pose / Joy is stale (dead-man counts as released)
RESYNC_THRESHOLD = 0.3      # rad, max |q_ik - q_measured| before re-sync
IK_GAIN = 0.5               # fraction of the ee error closed per tick, < 1 smooths the uneven Quest stream
IK_DAMPING = 1e-2
MAX_JOINT_VELOCITY = 1.57   # rad/s, below the controller rate limit (2.0 rad/s)
COLLISION_MARGIN = 0.01     # m
POSE_RESAMPLE_DELAY = 0.025  # s, see PoseTarget. 120 Hz stream: latest sample at most 18.5 ms old (dropped frame + ADB)
# When the collision barrier holds the IK back, the target would run away and the robot race to catch up
# once free: within BARRIER_ACTIVE_DISTANCE of a collision, the target is kept within MAX_BARRIER_LAG.
BARRIER_ACTIVE_DISTANCE = COLLISION_MARGIN + 0.005  # m
MAX_BARRIER_LAG = 0.02      # m
# Velocity feed-forward (feedforward_gain in teleop.yaml): the lead added to the target is bounded.
MAX_FEEDFORWARD_LEAD = 0.03      # m
MAX_FEEDFORWARD_LEAD_ROT = 0.2   # rad

# Quest Joy (oculus_broadcaster): buttons 0 = A/X, 1 = B/Y, 4 = grip; axis 2 = index trigger (0..1).
DEADMAN_BUTTON = 4
SCALE_DOWN_BUTTON = 0       # while tracking; dead-man released, the same button is HOME_BUTTON
SCALE_UP_BUTTON = 1
SCALE_STEP = 0.25
SCALE_MAX = 2.0
HOME_BUTTON = 0

# Gripper: the trigger sets the finger opening (released = open, pressed = closed).
GRIPPER_AXIS = 2
GRIPPER_OPEN = 0.11         # m, WSG-50 width
# Below 0 on purpose: the WSG script stops the fingers at its minimum width but sets the grip force from
# this target's depth in the part. -force_travel (wsg50_setup.yaml) gives max_force whatever the part width.
GRIPPER_CLOSED = -0.02      # m
GRIPPER_TRIGGER_DEADZONE = 0.05  # at each end of the trigger range
GRIPPER_RATE = 50.0         # Hz, max goal rate
GRIPPER_DEADBAND = 0.0005   # m, smaller width changes are not sent
GRIPPER_FILTER_TAU = 0.04   # s, low-pass on the trigger
GRIPPER_HYSTERESIS = 0.025  # trigger units, ignores finger tremor

# Return home (hold A, dead-man released): straight line in joint space to the configuration at startup.
HOME_SPEED = 0.5            # rad/s, farthest joint
HOME_ACCEL = 1.0            # rad/s^2
HOME_TOLERANCE = 1e-3       # rad

_FILTER_ATTRS = {
    "filter_min_cutoff": "min_cutoff",
    "filter_beta_pos": "beta_pos",
    "filter_beta_rot": "beta_rot",
    "filter_d_cutoff": "d_cutoff",
}


class PrlTeleopNode(Node):
    def __init__(self):
        # All parameters come from config/teleop.yaml (loaded by main()).
        super().__init__("prl_teleop_node", automatically_declare_parameters_from_overrides=True)
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        self._arm_names = list(p("arm_names"))
        self._ee_frames = {arm: str(p(f"ee_frame.{arm}")) for arm in self._arm_names}
        self._collision_avoidance = bool(p("collision_avoidance"))
        self._quest_gripper = bool(p("quest_gripper"))  # false: the gripper is driven by another node
        self._urdf_xml: str | None = None
        self._srdf_xml: str | None = None
        self._q_measured = None

        self.robot: RobotModel | None = None
        self.solver: PinkIKSolver | None = None
        self._synced = False

        def make_filter():
            return OneEuroPoseFilter(*(float(p(n)) for n in _FILTER_ATTRS))

        velocity_cutoff = float(p("feedforward_filter_cutoff"))
        self.targets = {
            arm: PoseTarget(make_filter(), delay=POSE_RESAMPLE_DELAY, velocity_cutoff=velocity_cutoff)
            for arm in self._arm_names
        }
        self._jumps_seen = {arm: 0 for arm in self._arm_names}
        self._feedforward_gain = float(p("feedforward_gain"))
        self._deadman_stamp = {arm: float("-inf") for arm in self._arm_names}  # last "held" Joy
        self._scale_pressed = {arm: (False, False) for arm in self._arm_names}
        self._home_stamp = {arm: float("-inf") for arm in self._arm_names}  # last Joy with HOME_BUTTON held
        self._home_down = {arm: False for arm in self._arm_names}  # HOME_BUTTON held in the latest Joy
        self._home_q: np.ndarray | None = None  # measured configuration at the first sync
        self._home_speed = 0.0
        self._homing = False
        self._gripper_trigger: dict[str, float | None] = {arm: None for arm in self._arm_names}  # latest axis
        self._gripper_filtered: dict[str, tuple[float, float] | None] = {arm: None for arm in self._arm_names}  # (value, time)
        self._gripper_held: dict[str, float | None] = {arm: None for arm in self._arm_names}  # after hysteresis
        self._gripper_sent: dict[str, tuple[float, float]] = {arm: (float("nan"), float("-inf")) for arm in self._arm_names}
        self._gripper_clients = {
            arm: ActionClient(self, GripperCommand, f"/{arm}_gripper_controller/gripper_cmd")
            for arm in self._arm_names
        }
        self.add_on_set_parameters_callback(self._on_set_params)  # ros2 param set filter_* / feedforward_gain live

        # Quest -> robot axes, row-major: d_robot = align_matrix @ d_quest (see calibrate_axes).
        align = np.array(p("align_matrix"), dtype=float).reshape(3, 3)
        position_scale = float(p("position_scale"))
        rotation_scale = float(p("rotation_scale"))
        self._rot_per_pos = rotation_scale / position_scale
        self.clutches = {
            arm: AnchorManager(position_scale=position_scale, align_matrix=align, rotation_scale=rotation_scale)
            for arm in self._arm_names
        }

        qos_fast = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        qos_js = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        qos_latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.create_subscription(String, p("robot_description_topic"), self._on_robot_description, qos_latched)
        if self._collision_avoidance:
            self.create_subscription(
                String, p("robot_description_semantic_topic"), self._on_robot_description_semantic, qos_latched
            )
        for arm in self._arm_names:
            # Before the pose subscription: the velocity of a sample is published (and handled) first.
            if self.has_parameter(f"velocity_topic.{arm}"):
                self.create_subscription(TwistStamped, p(f"velocity_topic.{arm}"),
                                         lambda msg, arm=arm: self._on_velocity(arm, msg), qos_fast)
            self.create_subscription(
                PoseStamped, p(f"target_topic.{arm}"), lambda msg, arm=arm: self._on_target_pose(arm, msg), qos_fast
            )
            self.create_subscription(Joy, p(f"joy_topic.{arm}"), lambda msg, arm=arm: self._on_joy(arm, msg), qos_fast)
        self.create_subscription(JointState, p("joint_states_topic"), self._on_joint_states, qos_js)
        self._pub = self.create_publisher(JointState, p("output_topic"), 10)

        self.create_timer(1.0 / RATE_HZ, self._tick)
        self.get_logger().info(f"teleop up ({self._arm_names}), waiting for URDF...")

    def _on_robot_description(self, msg: String) -> None:
        if self.robot is not None:
            return
        self._urdf_xml = msg.data
        self.robot = RobotModel(msg.data, self._ee_frames)
        # Must be capped before PinkIKSolver reads it.
        self.robot.model.velocityLimit = np.minimum(self.robot.model.velocityLimit, MAX_JOINT_VELOCITY)
        self.solver = PinkIKSolver(self.robot, gain=IK_GAIN, damping=IK_DAMPING)
        self.get_logger().info(f"model built ({len(self.robot.joint_names)} joints), waiting for /joint_states...")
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
        disabled = self.robot.build_collision_model(self._urdf_xml, self._srdf_xml, COLLISION_MARGIN)
        self.solver.enable_collision_avoidance(COLLISION_MARGIN)
        self.get_logger().info(
            f"IK collision avoidance on: {len(self.robot.collision_model.collisionPairs)} pairs, "
            f"disabled (always within margin): {disabled}"
        )

    def _on_target_pose(self, arm: str, msg: PoseStamped) -> None:
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= 0.0:  # unstamped publisher: reception time
            stamp = self._now()
        if not self.targets[arm].set_pose(msg.pose, stamp):
            self.get_logger().warn(f"{arm}: invalid controller orientation, pose ignored", throttle_duration_sec=1.0)

    def _on_velocity(self, arm: str, msg: TwistStamped) -> None:
        # Same stamp as the pose of the same headset sample: that's how PoseTarget pairs them.
        self.targets[arm].set_velocity(msg.twist, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)

    def _now(self) -> float:
        """Node clock in s: the time base of the pose stamps (headset emit time, on the host clock)."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_joy(self, arm: str, msg: Joy) -> None:
        def down(i: int) -> bool:
            return i < len(msg.buttons) and bool(msg.buttons[i])

        deadman = down(DEADMAN_BUTTON)
        if deadman:
            self._deadman_stamp[arm] = time.monotonic()
        self._home_down[arm] = down(HOME_BUTTON) and not deadman  # released = stop at once
        if self._home_down[arm]:
            self._home_stamp[arm] = time.monotonic()

        # Scale: rising edges only, one step per press. Scale down only while tracking (else: home).
        pressed = (down(SCALE_DOWN_BUTTON) and deadman, down(SCALE_UP_BUTTON))
        was = self._scale_pressed[arm]
        self._scale_pressed[arm] = pressed
        step = (pressed[1] and not was[1]) - (pressed[0] and not was[0])
        if step:
            tracker = self.clutches[arm]
            old = tracker.position_scale
            new = float(np.clip(round((old + step * SCALE_STEP) / SCALE_STEP) * SCALE_STEP, SCALE_STEP, SCALE_MAX))
            rot = new * self._rot_per_pos
            if new != old:
                tracker.set_scales(new, rot, self.targets[arm].get(self._now())[0])
            self.get_logger().info(f"{arm}: position_scale = {new:.2f}, rotation_scale = {rot:.2f}")

        if self._quest_gripper and GRIPPER_AXIS < len(msg.axes):
            self._gripper_trigger[arm] = float(msg.axes[GRIPPER_AXIS])  # sent from _tick

    def _update_gripper(self, arm: str) -> None:
        """Analog trigger -> finger opening, sent at most GRIPPER_RATE and only when it moved."""
        trigger = self._gripper_trigger[arm]
        if trigger is None:
            return
        now = time.monotonic()
        filtered = self._gripper_filtered[arm]
        if filtered is None:
            value = trigger
        else:
            alpha = 1.0 - np.exp(-(now - filtered[1]) / GRIPPER_FILTER_TAU)
            value = filtered[0] + alpha * (trigger - filtered[0])
        self._gripper_filtered[arm] = (value, now)
        held = self._gripper_held[arm]
        held = value if held is None else float(np.clip(held, value - GRIPPER_HYSTERESIS, value + GRIPPER_HYSTERESIS))
        self._gripper_held[arm] = held
        t = (held - GRIPPER_TRIGGER_DEADZONE) / (1.0 - 2.0 * GRIPPER_TRIGGER_DEADZONE)
        width = GRIPPER_OPEN + (GRIPPER_CLOSED - GRIPPER_OPEN) * float(np.clip(t, 0.0, 1.0))
        last_width, last_time = self._gripper_sent[arm]
        if now - last_time < 0.9 / GRIPPER_RATE:  # 0.9: tick jitter must not skip every other tick
            return
        if not np.isnan(last_width) and abs(width - last_width) < GRIPPER_DEADBAND:
            return
        if self._send_gripper(arm, width):
            self._gripper_sent[arm] = (width, now)

    def _send_gripper(self, arm: str, width: float) -> bool:
        client = self._gripper_clients[arm]
        if not client.server_is_ready():
            self.get_logger().warn(f"{arm}: gripper action server not available", throttle_duration_sec=2.0)
            return False
        goal = GripperCommand.Goal()
        goal.command.position = float(width)
        client.send_goal_async(goal)  # a new goal preempts the previous one
        self.get_logger().debug(f"{arm}: gripper -> {width * 1000:.1f} mm")
        return True

    def _deadman_held(self, arm: str) -> bool:
        # A dead broadcaster/topic counts as released.
        return time.monotonic() - self._deadman_stamp[arm] <= TARGET_TIMEOUT

    def _on_set_params(self, params) -> SetParametersResult:
        updates = {_FILTER_ATTRS[q.name]: float(q.value) for q in params if q.name in _FILTER_ATTRS}
        for target in self.targets.values():
            for attr, value in updates.items():
                setattr(target.filter, attr, value)
        if updates:
            self.get_logger().info(f"filter updated: {updates}")
        for q in params:
            if q.name == "feedforward_gain":
                self._feedforward_gain = float(np.clip(q.value, 0.0, 1.0))
                self.get_logger().info(f"feedforward_gain = {self._feedforward_gain:.2f}")
            elif q.name == "feedforward_filter_cutoff":
                for target in self.targets.values():
                    target.velocity_cutoff = float(q.value)
                self.get_logger().info(f"feedforward_filter_cutoff = {float(q.value):.1f} Hz")
        return SetParametersResult(successful=True)

    def _on_joint_states(self, msg: JointState) -> None:
        """Keeps the latest measured configuration; the first full one syncs the IK."""
        if self.robot is None:
            return
        by_name = dict(zip(msg.name, msg.position))
        missing = [j for j in self.robot.joint_names if j not in by_name]
        if missing:
            if not self._synced:
                self.get_logger().warn(f"joint_states missing {missing}, cannot sync IK", throttle_duration_sec=5.0)
            return
        q = self.robot.neutral()
        for name in self.robot.joint_names:
            q[self.robot.idx_q(name)] = by_name[name]
        self._q_measured = q
        if not self._synced:
            self.solver.reset_to(q)
            self._synced = True
            if self._home_q is None:
                self._home_q = q.copy()
                self.get_logger().info("home = configuration at startup (hold A, dead-man released, to go back)")
            self.get_logger().info("synced to measured joint state, IK ticks starting")

    def _home_held(self, arm: str) -> bool:
        # A dead broadcaster/topic counts as released.
        return self._home_down[arm] and time.monotonic() - self._home_stamp[arm] <= TARGET_TIMEOUT

    def _home_step(self, arms: list[str]) -> JointState | None:
        """One step of the joint-space move of `arms` to the home configuration, as the joint command."""
        dt = 1.0 / RATE_HZ
        q = self.solver.q
        idx = np.unique(np.concatenate([self.robot.arm_q_indices(arm) for arm in arms]))
        dq = self._home_q[idx] - q[idx]
        dist = float(np.max(np.abs(dq)))
        if dist < HOME_TOLERANCE:
            if self._home_speed > 0.0:
                self.get_logger().info(f"{arms}: home reached")
            self._home_speed = 0.0
            return None
        # Trapezoidal speed of the farthest joint, the others scaled with it (straight line in joint space).
        self._home_speed = min(self._home_speed + HOME_ACCEL * dt, HOME_SPEED, np.sqrt(2.0 * HOME_ACCEL * dist))
        step = min(self._home_speed * dt, dist)
        q_next = q.copy()
        q_next[idx] += dq * (step / dist)
        d_now, d_next = self.robot.min_collision_distance(q), self.robot.min_collision_distance(q_next)
        if d_next < COLLISION_MARGIN and d_next < d_now:
            self.get_logger().warn(f"home path blocked: collision distance {d_next * 1000:.0f} mm, stopped",
                                   throttle_duration_sec=1.0)
            self._home_speed = 0.0
            return None
        self.solver.configuration.update(q_next)
        for arm in self._arm_names:
            self.clutches[arm].hold(self.robot.forward_kinematics(q_next, arm))  # IK resumes from here
        qdot = np.zeros(self.robot.model.nv)
        for arm in arms:  # 1-DoF joints: idx_q == idx_v
            qdot[self.robot.arm_q_indices(arm)] = (q_next - q)[self.robot.arm_q_indices(arm)] / dt
        return self._joint_command(q_next, qdot)

    def _joint_command(self, q: np.ndarray, qdot: np.ndarray) -> JointState:
        q_by_name = self.robot.positions_by_name(q)
        v_by_name = self.robot.velocities_by_name(qdot)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.robot.joint_names
        msg.position = [q_by_name[n] for n in self.robot.joint_names]
        msg.velocity = [v_by_name[n] for n in self.robot.joint_names]
        return msg

    def _resync_if_diverged(self) -> None:
        """The IK integrates open-loop: if the robot didn't follow, re-sync to the measured state
        and re-anchor the clutches so the robot never races to catch up."""
        q_meas = self._q_measured
        err = np.max(np.abs(pin.difference(self.robot.model, self.solver.q, q_meas)))
        if err <= RESYNC_THRESHOLD:
            return
        self.get_logger().warn(f"IK diverged from robot ({err:.2f} rad) -> re-sync", throttle_duration_sec=1.0)
        self.solver.reset_to(q_meas)
        for arm, tracker in self.clutches.items():
            ee = self.robot.forward_kinematics(self.solver.q, arm)
            controller_pose, _ = self.targets[arm].get(self._now())
            if tracker.engaged and controller_pose is not None:
                tracker.engage(controller_pose, ee)
            else:
                tracker.hold(ee)

    def _drop_blocked_lag(self, arm: str, tracker: AnchorManager, controller_pose: pin.SE3, target: pin.SE3) -> pin.SE3:
        """Target `arm` actually sent to the IK: see BARRIER_ACTIVE_DISTANCE."""
        q = self.solver.q
        ee = self.robot.forward_kinematics(q, arm)
        if np.linalg.norm(target.translation - ee.translation) <= MAX_BARRIER_LAG:
            return target  # common case: no distance query
        dist = self.robot.min_collision_distance(q)
        if dist >= BARRIER_ACTIVE_DISTANCE or not tracker.limit_lag(ee, MAX_BARRIER_LAG):
            return target
        self.get_logger().info(
            f"{arm}: IK held by the collision barrier ({dist * 1000:.0f} mm), hand motion into it dropped",
            throttle_duration_sec=1.0)
        return tracker.compute_target(controller_pose)

    def _feedforward(self, arm: str, tracker: AnchorManager, target: pin.SE3) -> pin.SE3:
        """Target sent to the IK: `target` led by the controller velocity * dt / IK_GAIN.

        The IK closes IK_GAIN of the error per tick, so a target moving at v is followed v * dt / IK_GAIN
        behind; with the lead it is followed without lag (feedforward_gain = 1). The velocity is the one the
        controller measures (IMU, low-pass filtered), mapped to the robot like the pose. The collision
        barrier and the joint limits still bound the IK step."""
        if self._feedforward_gain <= 0.0 or not tracker.engaged:
            return target
        velocity = self.targets[arm].velocity(self._now())
        if velocity is None:  # no velocity (older APK) or controller not tracked
            return target
        linear, angular = tracker.target_velocity(*velocity)
        k = self._feedforward_gain / (IK_GAIN * RATE_HZ)
        lead, lead_rot = k * linear, k * angular  # angular: base frame
        lead *= min(1.0, MAX_FEEDFORWARD_LEAD / max(float(np.linalg.norm(lead)), 1e-9))
        lead_rot *= min(1.0, MAX_FEEDFORWARD_LEAD_ROT / max(float(np.linalg.norm(lead_rot)), 1e-9))
        return pin.SE3(pin.exp3(lead_rot) @ target.rotation, target.translation + lead)

    def _tick(self) -> None:
        for arm in self._arm_names:
            self._update_gripper(arm)  # independent of the IK and of the dead-man
        if self.robot is None or not self._synced:
            return
        self._resync_if_diverged()

        poses: dict[str, pin.SE3] = {}
        for arm in self._arm_names:
            controller_pose, age = self.targets[arm].get(self._now())
            tracker = self.clutches[arm]

            jumps = self.targets[arm].jumps
            if jumps != self._jumps_seen[arm]:
                self._jumps_seen[arm] = jumps
                if tracker.engaged and controller_pose is not None:
                    tracker.reanchor(controller_pose)
                    self.get_logger().warn(f"{arm}: controller tracking jump or gap, re-anchored (robot not moved)",
                                           throttle_duration_sec=1.0)

            if not tracker.has_target:
                tracker.hold(self.robot.forward_kinematics(self.solver.q, arm))

            held = self._deadman_held(arm)
            if held and not tracker.engaged and controller_pose is not None:
                # Re-anchor on every press: no jump to where the hand went while released.
                tracker.engage(controller_pose, self.robot.forward_kinematics(self.solver.q, arm))
                self.get_logger().info(f"{arm}: dead-man pressed -> tracking")
            elif not held and tracker.engaged:
                tracker.disengage()
                self.get_logger().info(f"{arm}: dead-man released -> holding pose")

            if tracker.engaged and age > TARGET_TIMEOUT:
                self.get_logger().warn(f"{arm}: target pose stale ({age:.2f} s), controller out of the cameras' view?",
                                       throttle_duration_sec=1.0)
            poses[arm] = tracker.compute_target(controller_pose if tracker.engaged else None)
            if tracker.engaged and self.solver.barriers:
                poses[arm] = self._drop_blocked_lag(arm, tracker, controller_pose, poses[arm])
            poses[arm] = self._feedforward(arm, tracker, poses[arm])

        # Return to home (hold-to-run), only while no arm is tracking.
        homing = [arm for arm in self._arm_names if self._home_held(arm)] if self._home_q is not None else []
        if homing and any(self.clutches[arm].engaged for arm in self._arm_names):
            homing = []
        if bool(homing) != self._homing:
            self._homing = bool(homing)
            self._home_speed = 0.0
            self.get_logger().info(f"{homing}: A held -> returning home" if homing else "A released -> home stopped")
        if homing:
            msg = self._home_step(homing)
            if msg is not None:
                self._pub.publish(msg)
            return

        try:
            q_next, qdot = self.solver.solve(poses, 1.0 / RATE_HZ)
        except Exception as exc:
            self.get_logger().warn(f"IK solve failed, holding last command: {exc}", throttle_duration_sec=1.0)
            return

        self._pub.publish(self._joint_command(q_next, qdot))


def main():
    # Package config/teleop.yaml first; a --params-file given on the command line overrides it.
    default_cfg = os.path.join(get_package_share_directory("prl_teleop"), "config", "teleop.yaml")
    rclpy.init(args=[sys.argv[0], "--ros-args", "--params-file", default_cfg, "--", *sys.argv[1:]])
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

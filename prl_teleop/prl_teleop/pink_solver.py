from __future__ import annotations

import numpy as np
import pinocchio as pin
import qpsolvers
from pink import Configuration, solve_ik
from pink.barriers import SelfCollisionBarrier
from pink.limits import ConfigurationLimit
from pink.tasks import FrameTask, PostureTask

from .robot_model import RobotModel


class PinkIKSolver:
    def __init__(
        self,
        robot: RobotModel,
        position_cost: float = 1.0,
        orientation_cost: float = 1.0,
        posture_cost: float = 1e-3,
        gain: float = 1.0,
        lm_damping: float = 1e-6,
        damping: float = 1e-2,
        use_limits: bool = True,
        solver: str | None = None,
    ):
        self.robot = robot
        # Tikhonov damping on the joint velocity (damped least squares): bounds joint speeds near
        # singularities (e.g. wrist_2 ~ 0) at the cost of a fraction of a mm of tracking error elsewhere.
        self.damping = damping
        self.solver = solver or ("daqp" if "daqp" in qpsolvers.available_solvers else qpsolvers.available_solvers[0])

        # One FrameTask per arm, all stacked into the same QP below — this is what makes the
        # solve "joint": the collision barrier sees both chains at once,
        # unlike running two independent single-arm solves.
        self.ee_tasks: dict[str, FrameTask] = {
            arm: FrameTask(
                frame,
                position_cost=position_cost,
                orientation_cost=orientation_cost,
                lm_damping=lm_damping,
                gain=gain,
            )
            for arm, frame in robot.ee_frames.items()
        }
        self.posture_task = PostureTask(cost=posture_cost)
        self.limits = [ConfigurationLimit(robot.model)] if use_limits else None
        # Velocity cap applied by scaling the whole step, not as per-joint QP bounds: box bounds make the
        # QP switch active sets from one tick to the next when a fast wrist rotation saturates a joint,
        # and the joints chatter. A uniform scale keeps the direction, the robot just moves slower.
        self.velocity_limit = robot.model.velocityLimit.copy() if use_limits else None

        self.barriers: list[SelfCollisionBarrier] = []
        self.configuration = self._configuration(robot.neutral())
        self.posture_task.set_target(self.configuration.q)

    def _configuration(self, q: np.ndarray) -> Configuration:
        return Configuration(
            self.robot.model, self.robot.data, q,
            collision_model=self.robot.collision_model, collision_data=self.robot.collision_data,
        )

    def enable_collision_avoidance(self, margin: float, n_pairs: int = 10) -> None:
        """Keep the `n_pairs` closest pairs of robot.collision_model at least `margin` (m) apart."""
        n_pairs = min(n_pairs, len(self.robot.collision_model.collisionPairs))
        # safe_displacement_gain=0: Pink's default (1) adds a pull toward zero motion on every tick, which
        # dragged normal teleop by ~7 mm even 20 cm away from anything. gain=5: approach speed <= 5 * distance.
        self.barriers = (
            [SelfCollisionBarrier(n_collision_pairs=n_pairs, gain=5.0, safe_displacement_gain=0.0, d_min=margin)]
            if n_pairs else []
        )
        self.configuration = self._configuration(self.configuration.q.copy())

    def reset_to(self, q: np.ndarray) -> None:
        """Re-anchor the internal configuration to q — call this once at startup (measured pose) and again
        any time the tracked configuration needs to be re-synced to the real robot."""
        q = self.robot.clip_to_limits(np.asarray(q, dtype=float))
        self.configuration = self._configuration(q)
        self.posture_task.set_target(self.configuration.q)

    @property
    def q(self) -> np.ndarray:
        return self.configuration.q.copy()

    def solve(self, targets: dict[str, pin.SE3], dt: float) -> tuple[np.ndarray, np.ndarray]:
        """One IK step toward `targets` (one pose per arm, keys must match the configured arm names).
        Returns (q_next, qdot): qdot is the QP's raw tangent-space output, q_next is q integrated by
        qdot over dt and clipped to the joint limits. Raises on an infeasible QP — the caller decides
        what "hold last command" means for its own control loop."""
        if targets.keys() != self.ee_tasks.keys():
            raise ValueError(f"targets {sorted(targets)} don't match configured arms {sorted(self.ee_tasks)}")
        for arm, target in targets.items():
            self.ee_tasks[arm].set_target(target)
        qdot = solve_ik(
            self.configuration,
            [*self.ee_tasks.values(), self.posture_task],
            dt,
            solver=self.solver,
            limits=self.limits,
            barriers=self.barriers or None,
            damping=self.damping,
            safety_break=False,
        )
        if self.velocity_limit is not None:
            ratio = np.max(np.abs(qdot) / self.velocity_limit)
            if ratio > 1.0:
                qdot = qdot / ratio
        q_next = self.robot.clip_to_limits(self.robot.integrate(self.configuration.q, qdot, dt))
        self.configuration.update(q_next)
        return q_next, qdot
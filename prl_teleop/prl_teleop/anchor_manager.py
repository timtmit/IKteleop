from __future__ import annotations

import numpy as np
import pinocchio as pin


class AnchorManager:
    """Clutch between the controller and the end-effector target.

    While engaged, the target is the end-effector pose at engage time plus the controller motion
    since then, mapped to the robot axes (d_robot = align_matrix @ d_quest) and scaled."""

    def __init__(self, position_scale: float, align_matrix: np.ndarray, rotation_scale: float):
        self.position_scale = position_scale
        self.rotation_scale = rotation_scale  # scales the rotation angle, axis unchanged
        self.R_align = align_matrix
        self.engaged = False
        self._reference: pin.SE3 | None = None  # controller pose at engage
        self._anchor: pin.SE3 | None = None     # end-effector pose at engage
        self._target: pin.SE3 | None = None

    @property
    def has_target(self) -> bool:
        return self._target is not None

    def engage(self, controller_pose: pin.SE3, ee_pose: pin.SE3) -> None:
        self._reference = controller_pose.copy()
        self._anchor = ee_pose.copy()
        self._target = ee_pose.copy()
        self.engaged = True

    def disengage(self) -> None:
        self.engaged = False

    def hold(self, ee_pose: pin.SE3) -> None:
        """Disengage and keep `ee_pose` as the target."""
        self.engaged = False
        self._target = ee_pose.copy()

    def reanchor(self, controller_pose: pin.SE3) -> None:
        """Restart from the current target, as if the dead-man was released and pressed again."""
        if self.engaged and self._target is not None:
            self.engage(controller_pose, self._target)

    def set_scales(self, position_scale: float, rotation_scale: float, controller_pose: pin.SE3 | None) -> None:
        # Re-anchor first, otherwise the new scale applied to the displacement so far would jump.
        if controller_pose is not None:
            self.reanchor(controller_pose)
        self.position_scale = position_scale
        self.rotation_scale = rotation_scale

    def compute_target(self, controller_pose: pin.SE3 | None) -> pin.SE3:
        if self._target is None:
            raise RuntimeError("compute_target() called before engage() or hold()")
        if not self.engaged:
            return self._target
        if controller_pose is None:
            raise RuntimeError("compute_target(): engaged without a controller pose")

        dp = self.position_scale * (self.R_align @ (controller_pose.translation - self._reference.translation))
        # Hand rotation in the Quest frame, expressed in the robot base frame and applied about the tool point.
        dR = self.R_align @ (controller_pose.rotation @ self._reference.rotation.T) @ self.R_align.T
        if self.rotation_scale != 1.0:
            dR = pin.exp3(self.rotation_scale * pin.log3(dR))
        self._target = pin.SE3(dR @ self._anchor.rotation, self._anchor.translation + dp)
        return self._target

    def target_velocity(self, linear: np.ndarray, angular: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Controller velocity (Quest frame) -> target velocity (robot base frame), as compute_target maps
        the poses. Zero while not engaged."""
        if not self.engaged:
            return np.zeros(3), np.zeros(3)
        return (self.position_scale * (self.R_align @ linear),
                self.rotation_scale * (self.R_align @ angular))

    def limit_lag(self, ee_pose: pin.SE3, max_lag: float) -> bool:
        """Shift the anchor so the target is at most `max_lag` (m) from the end-effector: the hand motion
        the robot could not follow is dropped. Returns True if the anchor moved."""
        if not self.engaged:
            return False
        lag = self._target.translation - ee_pose.translation
        dist = float(np.linalg.norm(lag))
        if dist <= max_lag:
            return False
        shift = lag * (1.0 - max_lag / dist)
        self._anchor = pin.SE3(self._anchor.rotation, self._anchor.translation - shift)
        self._target = pin.SE3(self._target.rotation, self._target.translation - shift)
        return True

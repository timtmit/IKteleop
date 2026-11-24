from __future__ import annotations
import pinocchio as pin
import numpy as np

class AnchorManager:
    def __init__(
        self,
        position_scale: float = 1.0,
        align_matrix: np.ndarray | None = None,
        rotation_scale: float = 1.0,
    ):
        self.position_scale = position_scale
        self.rotation_scale = rotation_scale  # scales the rotation angle, axis unchanged
        # Maps Quest world axes to robot base axes: d_robot = R_align @ d_quest.
        self.R_align = align_matrix if align_matrix is not None else np.eye(3)
        
        self._engaged = False
        self._anchor: pin.SE3 | None = None
        self._reference: pin.SE3 | None = None
        self._held: pin.SE3 | None = None

    @property
    def engaged(self) -> bool:
        return self._engaged

    @property
    def has_target(self) -> bool:
        return self._held is not None

    def engage(self, controller_pose: pin.SE3, robot_ee_pose: pin.SE3) -> None:
        self._reference = controller_pose.copy()
        self._anchor = robot_ee_pose.copy()
        self._held = robot_ee_pose.copy()
        self._engaged = True

    def disengage(self) -> None:
        self._engaged = False

    def hold(self, robot_ee_pose: pin.SE3) -> None:
        """Disengage and hold `robot_ee_pose` as the target."""
        self._engaged = False
        self._held = robot_ee_pose.copy()

    def set_scales(self, position_scale: float, rotation_scale: float, controller_pose: pin.SE3 | None) -> None:
        """Change the scales without moving the robot: while engaged, re-anchor on the current target,
        otherwise anchor + new_scale * (old displacement) would jump."""
        if self._engaged and controller_pose is not None and self._held is not None:
            self.engage(controller_pose, self._held)
        self.position_scale = position_scale
        self.rotation_scale = rotation_scale

    def compute_target(self, controller_pose: pin.SE3 | None) -> pin.SE3:
        if self._engaged:
            if controller_pose is None or self._anchor is None or self._reference is None:
                raise RuntimeError("compute_target(): engaged but missing a controller pose or an anchor")

            dp_vr = controller_pose.translation - self._reference.translation
            dp_global = self.R_align @ dp_vr
            dp_global *= self.position_scale

            # Hand rotation since engage, in the Quest world frame, mapped to the robot base frame:
            # turning the hand about the vertical turns the tool about the vertical, whatever the
            # tool or controller orientation.
            dR_world_vr = controller_pose.rotation @ self._reference.rotation.T
            dR_world = self.R_align @ dR_world_vr @ self.R_align.T
            if self.rotation_scale != 1.0:
                dR_world = pin.exp3(self.rotation_scale * pin.log3(dR_world))

            new_translation = self._anchor.translation + dp_global
            # Rotate about base-frame axes, pivoting on the tool point.
            new_rotation = dR_world @ self._anchor.rotation
            
            self._held = pin.SE3(new_rotation, new_translation)
            
        if self._held is None:
            raise RuntimeError("compute_target() called before any engage()")
        return self._held
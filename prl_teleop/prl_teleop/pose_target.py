"""Thread-safe holder for the latest teleop target pose, optionally One Euro filtered."""

from __future__ import annotations

import threading
import time

import numpy as np
import pinocchio as pin
from geometry_msgs.msg import Pose

class OneEuroPoseFilter:
    """One Euro filter (Casiez et al., CHI 2012) on an SE3 pose: the cutoff rises with the hand's
    speed, so it smooths hard when the hand is slow (kills tracking jitter) and barely when it
    moves fast (little lag). Rotation is filtered on SO(3) through log3/exp3."""

    def __init__(self, min_cutoff: float, beta_pos: float, beta_rot: float, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff  # Hz, cutoff when the hand is still
        self.beta_pos = beta_pos  # Hz per m/s
        self.beta_rot = beta_rot  # Hz per rad/s
        self.d_cutoff = d_cutoff  # Hz, smoothing of the speed estimate
        self._pose: pin.SE3 | None = None
        self._t = 0.0
        self._speed_pos = 0.0
        self._speed_rot = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * cutoff * dt))

    def __call__(self, pose: pin.SE3, t: float) -> pin.SE3:
        dt = t - self._t
        if self._pose is None or dt > 0.5:  # first sample or tracking gap: restart, don't smear the jump
            self._pose, self._t, self._speed_pos, self._speed_rot = pose.copy(), t, 0.0, 0.0
            return pose.copy()
        if dt <= 0.0:
            return self._pose.copy()
        self._t = t
        dp = pose.translation - self._pose.translation
        dr = pin.log3(self._pose.rotation.T @ pose.rotation)
        a_d = self._alpha(self.d_cutoff, dt)
        self._speed_pos += a_d * (np.linalg.norm(dp) / dt - self._speed_pos)
        self._speed_rot += a_d * (np.linalg.norm(dr) / dt - self._speed_rot)
        a_pos = self._alpha(self.min_cutoff + self.beta_pos * self._speed_pos, dt)
        a_rot = self._alpha(self.min_cutoff + self.beta_rot * self._speed_rot, dt)
        self._pose = pin.SE3(self._pose.rotation @ pin.exp3(a_rot * dr), self._pose.translation + a_pos * dp)
        return self._pose.copy()


class PoseTarget:
    def __init__(self, pose_filter: OneEuroPoseFilter | None = None):
        self._filter = pose_filter
        self._lock = threading.Lock()
        self._pose: pin.SE3 | None = None
        self._stamp: float = 0.0

    def set_pose(self, pose: Pose) -> bool:
        """Returns False (pose ignored) if the orientation isn't a usable quaternion."""
        p = np.array([pose.position.x, pose.position.y, pose.position.z])
        q = np.array([pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])
        n = np.linalg.norm(q)
        # The Oculus HW interface publishes (0,0,0,0) until a controller is tracked.
        if not (np.isfinite(n) and n > 0.5 and np.all(np.isfinite(p))):
            return False
        self.set(pin.SE3(pin.Quaternion(q / n), p))
        return True

    def set(self, pose: pin.SE3) -> None:
        now = time.monotonic()
        with self._lock:
            self._pose = self._filter(pose, now) if self._filter is not None else pose
            self._stamp = now

    def get(self) -> tuple[pin.SE3 | None, float]:
        """Returns (pose, age_seconds). pose is None if nothing has ever been received."""
        with self._lock:
            if self._pose is None:
                return None, float("inf")
            return self._pose.copy(), time.monotonic() - self._stamp
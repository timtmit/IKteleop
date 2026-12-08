"""Controller pose received from the Quest: filtered, then resampled at the IK rate."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np
import pinocchio as pin
from geometry_msgs.msg import Pose


class OneEuroPoseFilter:
    """One Euro filter (Casiez et al., CHI 2012) on an SE3 pose: strong smoothing when the hand is slow,
    little lag when it moves fast. Rotation is filtered on SO(3)."""

    def __init__(self, min_cutoff: float, beta_pos: float, beta_rot: float, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff  # Hz, cutoff when the hand is still
        self.beta_pos = beta_pos      # Hz per m/s
        self.beta_rot = beta_rot      # Hz per rad/s
        self.d_cutoff = d_cutoff      # Hz, smoothing of the speed estimate
        self.reset()

    def reset(self) -> None:
        self._pose: pin.SE3 | None = None
        self._t = 0.0
        self._speed_pos = 0.0
        self._speed_rot = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * cutoff * dt))

    def __call__(self, pose: pin.SE3, t: float) -> pin.SE3:
        if self._pose is None:
            self._pose, self._t = pose.copy(), t
            return pose.copy()
        dt = t - self._t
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
    """Latest controller poses, stamped with the headset time (node clock) and One Euro filtered.

    get(now) interpolates the pose at `now - delay`: the 50 Hz IK sees a smooth motion instead of the
    uneven steps of the ~72 Hz headset stream. `delay` must cover the sample period plus the transport
    jitter so that time is almost always between two received samples.

    A tracking jump (the headset re-localized) or a gap (the controller was not tracked) restarts the
    history and increments `jumps`: the owner then re-anchors."""

    # Faster than a hand can move between two samples.
    JUMP_MIN_DIST = 0.03       # m
    JUMP_MAX_SPEED = 3.0       # m/s
    JUMP_MIN_ANGLE = 0.3       # rad
    JUMP_MAX_ANG_SPEED = 20.0  # rad/s

    def __init__(self, pose_filter: OneEuroPoseFilter, delay: float, max_gap: float = 0.1):
        self.filter = pose_filter
        self._delay = delay      # s
        self._max_gap = max_gap  # s
        self._lock = threading.Lock()
        self._samples: deque[tuple[float, pin.SE3]] = deque(maxlen=32)  # (stamp, filtered pose)
        self._last_raw: tuple[float, pin.SE3] | None = None
        self.jumps = 0

    def set_pose(self, pose: Pose, stamp: float) -> bool:
        """Returns False (pose ignored) if the orientation is not a usable quaternion."""
        p = np.array([pose.position.x, pose.position.y, pose.position.z])
        q = np.array([pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])
        n = np.linalg.norm(q)
        # The Oculus HW interface publishes (0,0,0,0) until a controller is tracked.
        if not (np.isfinite(n) and n > 0.5 and np.all(np.isfinite(p))):
            return False
        self.set(pin.SE3(pin.Quaternion(q / n), p), stamp)
        return True

    def set(self, pose: pin.SE3, stamp: float) -> None:
        with self._lock:
            if self._samples and stamp <= self._samples[-1][0]:
                return  # repeated or out of order
            if self._last_raw is not None and (stamp - self._last_raw[0] > self._max_gap
                                               or self._is_jump(*self._last_raw, pose, stamp)):
                self._samples.clear()
                self.filter.reset()
                self.jumps += 1
            self._last_raw = (stamp, pose)
            self._samples.append((stamp, self.filter(pose, stamp)))

    def _is_jump(self, t0: float, pose0: pin.SE3, pose1: pin.SE3, t1: float) -> bool:
        dt = max(t1 - t0, 1e-3)
        dist = float(np.linalg.norm(pose1.translation - pose0.translation))
        angle = float(np.linalg.norm(pin.log3(pose0.rotation.T @ pose1.rotation)))
        return (dist > self.JUMP_MIN_DIST and dist / dt > self.JUMP_MAX_SPEED) or (
            angle > self.JUMP_MIN_ANGLE and angle / dt > self.JUMP_MAX_ANG_SPEED)

    def get(self, now: float) -> tuple[pin.SE3 | None, float]:
        """(pose at now - delay, age of the last sample). Pose None if nothing was received."""
        with self._lock:
            if not self._samples:
                return None, float("inf")
            t_last, pose_last = self._samples[-1]
            age = now - t_last
            t = now - self._delay
            if t >= t_last:
                return pose_last.copy(), age  # never extrapolate
            i = len(self._samples) - 1  # first sample after t
            while i > 0 and self._samples[i - 1][0] > t:
                i -= 1
            if i == 0:
                return self._samples[0][1].copy(), age
            (t0, pose0), (t1, pose1) = self._samples[i - 1], self._samples[i]
            a = (t - t0) / (t1 - t0)
            rot = pose0.rotation @ pin.exp3(a * pin.log3(pose0.rotation.T @ pose1.rotation))
            return pin.SE3(rot, (1.0 - a) * pose0.translation + a * pose1.translation), age

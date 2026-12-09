"""Controller pose received from the Quest: filtered, then resampled at the IK rate."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np
import pinocchio as pin
from geometry_msgs.msg import Pose, Twist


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

    A tracking jump (the headset corrected its estimate of the controller) or a gap (the controller was
    not tracked) restarts the history and increments `jumps`: the owner then re-anchors.

    Jump test with the controller velocity (IMU, see set_velocity): a real motion moves the pose by
    about velocity * dt, a correction moves it without any velocity. The reported velocity lags the
    pose (predicted to the display time) by ~VEL_LAG samples: the tolerance grows with the velocity
    change over that lag, so it stays tight when the hand is still or moves steadily. Samples without
    velocity (older APK) fall back to a speed test, which also fires on fast hand motions."""

    VEL_LAG = 3                # samples
    VEL_TOL_POS = 0.005        # m
    VEL_TOL_ROT = 0.035        # rad
    VEL_TOL_GAIN = 2.0         # x velocity change over the lag * dt

    # Fallback without velocity: faster than a hand can move between two samples.
    JUMP_MIN_DIST = 0.03       # m
    JUMP_MAX_SPEED = 3.0       # m/s
    JUMP_MIN_ANGLE = 0.3       # rad
    JUMP_MAX_ANG_SPEED = 20.0  # rad/s

    def __init__(self, pose_filter: OneEuroPoseFilter, delay: float, max_gap: float = 0.1,
                 velocity_cutoff: float = 10.0):
        self.filter = pose_filter
        self._delay = delay      # s
        self._max_gap = max_gap  # s
        self._lock = threading.Lock()
        self._samples: deque[tuple[float, pin.SE3]] = deque(maxlen=32)  # (stamp, filtered pose)
        # (stamp, raw pose, velocity (linear, angular) or None), the last VEL_LAG
        self._raw: deque[tuple[float, pin.SE3, np.ndarray | None]] = deque(maxlen=self.VEL_LAG)
        self._velocities: dict[float, np.ndarray] = {}  # stamp -> velocity, waiting for its pose
        self.velocity_cutoff = velocity_cutoff  # Hz, low-pass of the velocity returned by velocity()
        self._velocity: tuple[float, np.ndarray] | None = None  # (stamp, filtered velocity)
        self.jumps = 0

    def set_velocity(self, twist: Twist, stamp: float) -> None:
        """Controller velocity of the sample `stamp`, in the pose frame. Must arrive before its pose
        (the broadcaster publishes it first); a pose without velocity gets the fallback test."""
        v = np.array([twist.linear.x, twist.linear.y, twist.linear.z,
                      twist.angular.x, twist.angular.y, twist.angular.z])
        if not np.all(np.isfinite(v)):
            return
        with self._lock:
            if len(self._velocities) > 8:  # poses not received (controller not tracked)
                self._velocities.clear()
            self._velocities[stamp] = v
            # Low-pass: the IMU velocity carries the hand tremor that the pose filter removes.
            if self._velocity is None or not 0.0 < stamp - self._velocity[0] <= self._max_gap:
                self._velocity = (stamp, v)
            else:
                t0, v0 = self._velocity
                alpha = 1.0 - np.exp(-2.0 * np.pi * self.velocity_cutoff * (stamp - t0))
                self._velocity = (stamp, v0 + alpha * (v - v0))

    def velocity(self, now: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Filtered controller velocity (linear, angular), in the pose frame. None if older than max_gap.
        The latest one: it lags the pose by ~VEL_LAG samples, about the delay at which get() samples it."""
        with self._lock:
            if self._velocity is None or now - self._velocity[0] > self._max_gap:
                return None
            v = self._velocity[1]
            return v[:3].copy(), v[3:].copy()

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
            velocity = self._velocities.pop(stamp, None)
            if self._samples and stamp <= self._samples[-1][0]:
                return  # repeated or out of order
            if self._raw and stamp - self._raw[-1][0] > self._max_gap:
                self._raw.clear()  # the velocity history is broken too
                self._restart()
            elif self._raw and self._is_jump(pose, stamp, velocity):
                self._restart()
            self._raw.append((stamp, pose, velocity))
            self._samples.append((stamp, self.filter(pose, stamp)))

    def _restart(self) -> None:
        self._samples.clear()
        self.filter.reset()
        self.jumps += 1

    def _is_jump(self, pose1: pin.SE3, t1: float, v1: np.ndarray | None) -> bool:
        t0, pose0, v0 = self._raw[-1]
        dt = max(t1 - t0, 1e-3)
        v_lag = self._raw[0][2] if len(self._raw) == self.VEL_LAG else None  # VEL_LAG samples before
        if v1 is not None and v0 is not None and v_lag is not None:
            v_mean = 0.5 * (v0 + v1)
            pos_error = np.linalg.norm(pose1.translation - pose0.translation - v_mean[:3] * dt)
            # angular velocity in the pose frame: R1 = exp(w dt) R0
            rot_error = np.linalg.norm(pin.log3((pin.exp3(v_mean[3:] * dt) @ pose0.rotation).T @ pose1.rotation))
            dv = np.abs(v1 - v_lag) * dt * self.VEL_TOL_GAIN
            return bool(pos_error > self.VEL_TOL_POS + np.linalg.norm(dv[:3])
                        or rot_error > self.VEL_TOL_ROT + np.linalg.norm(dv[3:]))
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

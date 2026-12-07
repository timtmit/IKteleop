"""Measure the Quest -> robot axis mapping: move the hand along +x, +y, +z of the robot frame
(e.g. base_link, as shown in RViz) and print the matching `align_matrix` parameter."""

from __future__ import annotations

import sys
import threading
import time

import numpy as np
import rclpy
import rclpy.executors
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


def align_from_moves(quest_moves: list[np.ndarray]) -> np.ndarray:
    """quest_moves[i] = Quest displacement measured for a hand move along robot axis i.
    Returns the orthogonal M closest to d_robot = M @ d_quest (det sign kept as measured)."""
    Q = np.column_stack([q / np.linalg.norm(q) for q in quest_moves])  # M @ Q = I
    U, _, Vt = np.linalg.svd(np.linalg.inv(Q))
    return U @ Vt


class PoseRecorder(Node):
    def __init__(self, topic: str):
        super().__init__("calibrate_axes")
        self._lock = threading.Lock()
        self._samples: list[np.ndarray] = []
        self.create_subscription(PoseStamped, topic, self._on_pose, qos_profile_sensor_data)

    def _on_pose(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        with self._lock:
            self._samples.append(np.array([p.x, p.y, p.z]))

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return self._samples[-1].copy() if self._samples else None

    def still_position(self, duration: float = 0.7) -> tuple[np.ndarray, float]:
        """Mean position over `duration`, and how much the hand moved during it [m]."""
        with self._lock:
            self._samples.clear()
        time.sleep(duration)
        with self._lock:
            if not self._samples:
                raise RuntimeError("no pose received - is the broadcaster running and the controller tracked?")
            pts = np.array(self._samples)
        return pts.mean(axis=0), float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))


AXES = (("+X", "RED"), ("+Y", "GREEN"), ("+Z", "BLUE"))
STILL_TOL = 0.01   # m, hand motion allowed while a position is recorded
MIN_MOVE = 0.10    # m


def wait_enter_with_live_distance(node: PoseRecorder, p0: np.ndarray) -> None:
    """Show the distance from p0 live until Enter is pressed."""
    done = threading.Event()
    threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
    while not done.wait(0.1):
        p = node.latest()
        if p is not None:
            cm = np.linalg.norm(p - p0) * 100
            hint = "keep going" if cm < 15 else ("good, now STOP and hold still, then press Enter" if cm < 35 else "too far, ~20 cm is enough")
            print(f"\r      moved {cm:5.1f} cm  ({hint})          ", end="", flush=True)
    print()


def record_still(node: PoseRecorder, what: str) -> np.ndarray:
    """Record a position, again until the hand was still."""
    while True:
        print(f"      recording {what}... DO NOT MOVE", flush=True)
        p, motion = node.still_position()
        if motion <= STILL_TOL:
            print(f"      OK, {what} recorded.")
            return p
        input(f"      your hand moved {motion * 100:.1f} cm during the recording. Hold it STILL and press Enter to retry...")


def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "/oculus_broadcaster/right/pose"
    rclpy.init()
    node = PoseRecorder(topic)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    print(f"""
Quest -> robot axis calibration ({topic})
=========================================
Reference: the robot frame shown in RViz (fixed frame = robot root, axes X red, Y green, Z blue).
For each of the 3 axes:
  1. hold the controller STILL anywhere, press Enter   (start point is recorded)
  2. MOVE it ~20 cm straight along the axis arrow, without turning the wrist
  3. STOP, hold STILL, press Enter                     (end point is recorded)
The end point of an axis can be the start point of the next one: no need to come back.""")
    moves = []
    try:
        for i, (axis, color) in enumerate(AXES, 1):
            while True:
                print(f"\n[{i}/3] Robot {axis} axis ({color} arrow in RViz)")
                input("  1. Hold the controller STILL, then press Enter.")
                p0 = record_still(node, "start point")
                print(f"  2. MOVE NOW: ~20 cm along {axis} (direction of the {color} arrow).")
                print("  3. Then STOP, hold STILL, and press Enter.")
                wait_enter_with_live_distance(node, p0)
                d = record_still(node, "end point") - p0
                if np.linalg.norm(d) >= MIN_MOVE:
                    break
                print(f"  !! moved only {np.linalg.norm(d) * 100:.0f} cm (need >= {MIN_MOVE * 100:.0f} cm): redo this axis.")
            print(f"  -> robot {axis}  <-  Quest displacement {np.round(d, 3)} ({np.linalg.norm(d) * 100:.0f} cm)")
            moves.append(d)
    finally:
        # Stop spinning before destroying anything, or the C++ side aborts at exit.
        executor.shutdown()
        spin.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()

    M = align_from_moves(moves)
    print("\nMeasured matrix:\n", np.round(M, 2), f"\ndet = {np.linalg.det(M):+.0f}")
    print('\nMeasured (exact):\n-p "align_matrix:=[' + ", ".join(f"{v:.3f}" for v in M.ravel()) + ']"')

    # Nearest Quest axis per robot axis (signed permutation).
    snapped = np.zeros((3, 3))
    for i, row in enumerate(M):
        j = int(np.argmax(np.abs(row)))
        snapped[i, j] = np.sign(row[j])
    if np.allclose(snapped @ snapped.T, np.eye(3)):
        errs = np.degrees(np.arccos(np.clip(np.abs(M).max(axis=1), -1, 1)))
        print(f"\nNearest Quest axes (error x/y/z: {errs[0]:.0f}/{errs[1]:.0f}/{errs[2]:.0f} deg):")
        print('-p "align_matrix:=[' + ", ".join(f"{v:.1f}" for v in snapped.ravel() + 0.0) + ']"')
    else:
        print("\nNo consistent axis permutation: use the measured matrix.")


if __name__ == "__main__":
    main()

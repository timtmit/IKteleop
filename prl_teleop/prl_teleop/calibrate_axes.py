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

    def mean_position(self, duration: float = 0.5) -> np.ndarray:
        with self._lock:
            self._samples.clear()
        time.sleep(duration)
        with self._lock:
            if not self._samples:
                raise RuntimeError("no pose received - is the broadcaster running and the controller tracked?")
            return np.mean(self._samples, axis=0)


def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "/oculus_broadcaster/right/pose"
    rclpy.init()
    node = PoseRecorder(topic)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    moves = []
    try:
        for axis in ("+x", "+y", "+z"):
            input("\nHold your hand still, then press Enter...")
            p0 = node.mean_position()
            input(f"Move your hand about 20 cm along robot {axis}, hold it still, then press Enter...")
            d = node.mean_position() - p0
            print(f"  robot {axis}  <-  Quest displacement {np.round(d, 3)} ({np.linalg.norm(d) * 100:.0f} cm)")
            if np.linalg.norm(d) < 0.05:
                raise RuntimeError("move < 5 cm, start over with a larger move")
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

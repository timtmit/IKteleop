"""Measure the Quest -> robot axis mapping (`align_matrix` in config/teleop.yaml).

Move the controller ~20 cm along +X, +Y, +Z of the robot frame shown in RViz, grip held during each
move. Run it with only `ros2 launch oculus_description oculus.launch.py`, NOT with the teleop node
(the grip is its dead-man)."""

from __future__ import annotations

import argparse
import collections
import queue
import threading
import time

import numpy as np
import rclpy
import rclpy.executors
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy

GRIP_BUTTON = 4     # oculus_broadcaster Joy
POINT_WINDOW = 0.2  # s, a point is the mean position over this window before the press / release
STILL_TOL = 0.01    # m, hand motion allowed in that window
MIN_MOVE = 0.10     # m
AXES = (("+X", "RED"), ("+Y", "GREEN"), ("+Z", "BLUE"))


def align_from_moves(quest_moves: list[np.ndarray]) -> np.ndarray:
    """quest_moves[i]: Quest displacement for a move along robot axis i.
    Returns the rotation M closest to d_robot = M @ d_quest."""
    Q = np.column_stack([q / np.linalg.norm(q) for q in quest_moves])  # M @ Q = I
    U, _, Vt = np.linalg.svd(np.linalg.inv(Q))
    return U @ Vt


class GripRecorder(Node):
    """Controller positions and grip press / release events."""

    def __init__(self, pose_topic: str, joy_topic: str):
        super().__init__("calibrate_axes")
        self._lock = threading.Lock()
        self._samples: collections.deque[tuple[float, np.ndarray]] = collections.deque(maxlen=500)
        self._grip: bool | None = None
        self.joy_received = False
        self.pose_topic, self.joy_topic = pose_topic, joy_topic
        self.events: queue.Queue[tuple[str, float]] = queue.Queue()  # ("press" | "release", time)
        self.create_subscription(PoseStamped, pose_topic, self._on_pose, qos_profile_sensor_data)
        self.create_subscription(Joy, joy_topic, self._on_joy, qos_profile_sensor_data)

    def _on_pose(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        with self._lock:
            self._samples.append((time.monotonic(), np.array([p.x, p.y, p.z])))

    def _on_joy(self, msg: Joy) -> None:
        self.joy_received = True
        grip = GRIP_BUTTON < len(msg.buttons) and bool(msg.buttons[GRIP_BUTTON])
        if self._grip is not None and grip != self._grip:
            self.events.put(("press" if grip else "release", time.monotonic()))
        self._grip = grip

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return self._samples[-1][1].copy() if self._samples else None

    def point_before(self, t: float) -> tuple[np.ndarray | None, float]:
        """Mean position over the POINT_WINDOW before t, and how much the hand moved in it [m]."""
        with self._lock:
            pts = [p for (ts, p) in self._samples if t - POINT_WINDOW <= ts <= t]
        if not pts:
            return None, 0.0
        pts = np.array(pts)
        return pts.mean(axis=0), float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

    def clear_events(self) -> None:
        while not self.events.empty():
            self.events.get_nowait()


def wait_event(node: GripRecorder, kind: str, live_from: np.ndarray | None = None) -> float:
    """Wait for a grip `kind` event; with live_from, show the distance moved from it meanwhile."""
    start, warned = time.monotonic(), False
    while True:
        try:
            event, t = node.events.get(timeout=0.1)
        except queue.Empty:
            if not warned and time.monotonic() - start > 3.0 and (not node.joy_received or node.latest() is None):
                warned = True
                missing = [t for t, ok in ((node.joy_topic, node.joy_received), (node.pose_topic, node.latest() is not None))
                           if not ok]
                print(f"  !! nothing received on {', '.join(missing)}: is the Quest launched "
                      "(ros2 launch oculus_description oculus.launch.py) and the controller tracked?", flush=True)
            if live_from is not None and (p := node.latest()) is not None:
                cm = np.linalg.norm(p - live_from) * 100
                hint = ("keep going" if cm < 15 else
                        "good: STOP, hold still, then release the grip" if cm < 35 else "too far, ~20 cm is enough")
                print(f"\r      moved {cm:5.1f} cm  ({hint})          ", end="", flush=True)
            continue
        if event == kind:
            if live_from is not None:
                print()
            return t


def record_axis(node: GripRecorder, axis: str, color: str) -> np.ndarray | None:
    """One grip press -> release move. Returns the Quest displacement, None if it has to be redone."""
    node.clear_events()
    print("  1. Hold the controller STILL, then PRESS the grip (and keep it pressed).")
    p0, motion = node.point_before(wait_event(node, "press"))
    if p0 is None:
        print("  !! no controller pose received: is the broadcaster running and the controller tracked?")
        return None
    if motion > STILL_TOL:
        print(f"  !! the hand moved {motion * 100:.1f} cm when the grip was pressed: hold it still first.")
        return None
    print(f"  2. Grip pressed, start recorded. MOVE ~20 cm along {axis} (direction of the {color} arrow).")
    release = wait_event(node, "release", live_from=p0)
    p1, motion = node.point_before(release)
    if p1 is None:
        print("  !! controller pose lost during the move.")
        return None
    if motion > STILL_TOL:
        print(f"  !! the hand was still moving ({motion * 100:.1f} cm) when the grip was released: "
              "stop, then release.")
        return None
    d = p1 - p0
    if np.linalg.norm(d) < MIN_MOVE:
        print(f"  !! moved only {np.linalg.norm(d) * 100:.0f} cm (need >= {MIN_MOVE * 100:.0f} cm).")
        return None
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pose_topic", nargs="?", default="/oculus_broadcaster/right/pose")
    parser.add_argument("joy_topic", nargs="?", default=None,
                        help="default: the pose topic with /pose replaced by /joy")
    args, _ = parser.parse_known_args()
    joy_topic = args.joy_topic or args.pose_topic.rsplit("/", 1)[0] + "/joy"

    rclpy.init()
    node = GripRecorder(args.pose_topic, joy_topic)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    print(f"""
Quest -> robot axis calibration ({args.pose_topic}, grip from {joy_topic})
The teleop node must NOT be running. Axes: robot frame in RViz (X red, Y green, Z blue).
For each axis: hold still, press the grip, move ~20 cm along the axis, stop, release.""")
    moves = []
    try:
        for i, (axis, color) in enumerate(AXES, 1):
            print(f"\n[{i}/3] Robot {axis} axis ({color} arrow in RViz)")
            while (d := record_axis(node, axis, color)) is None:
                print("  Redo this axis.")
            print(f"  -> robot {axis}  <-  Quest displacement {np.round(d, 3)} ({np.linalg.norm(d) * 100:.0f} cm)")
            moves.append(d)
    finally:
        # Stop spinning before destroying the node, or rclpy aborts at exit.
        executor.shutdown()
        spin.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()

    M = align_from_moves(moves)
    print("\nMeasured matrix:\n", np.round(M, 2), f"\ndet = {np.linalg.det(M):+.0f}")
    print('\nMeasured (exact):\n-p "align_matrix:=[' + ", ".join(f"{v:.3f}" for v in M.ravel()) + ']"')

    # Nearest signed permutation.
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

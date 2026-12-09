"""LeRobot episode recorder driven by the left Quest controller.

Writes the same dataset format as teleop_share's lerobot_recorder (LeRobot v3, robot_type
mantis_follower), so datasets train the same way:
  action      = `<joint>.pos` from the IK output, i.e. the joint command sent to the controller
                (/safe_joint_controller/target) + binary `gripper.pos`
  observation = `<joint>.pos` from /joint_states + `gripper.pos` + one image per camera
  meta/intrinsics.json + meta/extrinsics.json beside the dataset
One frame per primary-camera image. Buttons (left Joy): X = start / stop, Y = discard.
Robot values are taken at the primary image's header.stamp (capture time, cameras in time_domain
"global"), not at its arrival: images arrive ~0.2 s after capture.
"""
import bisect
import collections
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Joy, JointState

ROBOT_TYPE = "mantis_follower"
CAM_STALE_S = 1.5  # a camera silent for longer refuses the episode start
PAIR_WAIT_S = 0.2  # max wait (wall clock) for the secondaries of a primary before pairing what is there
HIST_LEN = 8       # secondary images kept for pairing: must cover PAIR_WAIT_S + the lag at the camera rate
STATE_HIST_S = 2.0  # robot state history: must cover the camera latency (~0.2 s) + PAIR_WAIT_S
STATE_TOL_S = 0.1   # max gap between an image stamp and the robot samples around it


def to_rgb(msg):
    """sensor_msgs/Image -> HWC uint8 RGB, honoring the row stride."""
    enc = msg.encoding.lower()
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if ch is None:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    img = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    img = img[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
    if enc == "mono8":
        img = np.repeat(img, 3, axis=2)
    elif enc.startswith("bgr"):
        img = img[:, :, [2, 1, 0]]
    return np.ascontiguousarray(img[:, :, :3])


def to_depth(msg):
    """sensor_msgs/Image 16UC1 -> (H, W, 1) uint16 millimetres."""
    if msg.encoding.lower() not in ("16uc1", "mono16"):
        raise ValueError(f"depth encoding {msg.encoding!r} is not 16UC1/mono16")
    img = np.frombuffer(bytes(msg.data), ">u2" if msg.is_bigendian else "<u2")
    img = img.reshape(msg.height, msg.step // 2)[:, : msg.width]
    return np.ascontiguousarray(img.astype(np.uint16)[:, :, None])


def stamp_s(msg):
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec


def push(series, t, value):
    """Append to a time-sorted (stamp, value) deque, dropping samples older than STATE_HIST_S
    but always keeping one at or before the cutoff (so a held value is never lost)."""
    if series and t < series[-1][0]:
        series.clear()  # stamp went backwards (clock reset): restart the history
    series.append((t, value))
    while len(series) > 1 and series[1][0] <= t - STATE_HIST_S:
        series.popleft()


def value_at(series, t, interp=True):
    """Value of a (stamp, value) series at t, or None when there is no sample close enough.

    interp=True: linear interpolation between the samples around t (measured positions), within
    STATE_TOL_S of a sample. interp=False: last value at or before t, however old (held command).
    """
    if not series:
        return None
    if t is None:
        return series[-1][1]
    i = bisect.bisect_right(series, t, key=lambda e: e[0])
    if not interp:
        return series[i - 1][1] if i else None
    if i == 0:
        t1, v1 = series[0]
        return v1 if t1 - t <= STATE_TOL_S else None
    t0, v0 = series[i - 1]
    if i == len(series):
        return v0 if t - t0 <= STATE_TOL_S else None
    t1, v1 = series[i]
    if t1 - t0 > 2 * STATE_TOL_S:  # hole in the stream: take the nearest side if close enough
        return v0 if t - t0 <= STATE_TOL_S else v1 if t1 - t <= STATE_TOL_S else None
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 > t0 else v1


class RecorderNode(Node):
    def __init__(self):
        super().__init__("episode_recorder")
        self.declare_parameter("record_config", "")  # default: <share>/config/recorder.yaml
        self.declare_parameter("arm_joints", [
            "right_shoulder_pan_joint", "right_shoulder_lift_joint", "right_elbow_joint",
            "right_wrist_1_joint", "right_wrist_2_joint", "right_wrist_3_joint"])
        self.declare_parameter("gripper_joint", "right_gripper_joint")
        # Gripper action is binary like teleop_share's (grip_open / grip_close command values).
        # shortcut: no gripper command exists in this teleop, so it is derived from the measured
        # opening (closed below grip_closed_below); read the real command once one is published.
        self.declare_parameter("grip_open", 0.11)
        self.declare_parameter("grip_close", 0.0)
        self.declare_parameter("grip_closed_below", 0.10)
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("action_topic", "/safe_joint_controller/target")
        self.declare_parameter("buttons_topic", "/quest_broadcaster/left/joy")
        self.declare_parameter("start_stop_button", 0)  # left Joy: 0 = X
        self.declare_parameter("discard_button", 1)     # left Joy: 1 = Y
        self.declare_parameter("voice", False)          # spoken episode events (spd-say / espeak)
        self.declare_parameter("voice_device", "")      # ALSA device for espeak | aplay, "" = default
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        cfg_file = str(p("record_config"))
        if not cfg_file:
            from ament_index_python.packages import get_package_share_directory
            cfg_file = os.path.join(get_package_share_directory("prl_teleop"), "config", "recorder.yaml")
        with open(cfg_file) as f:
            cfg = (yaml.safe_load(f) or {})["record"]

        self.arm = list(p("arm_joints"))
        # Joint names written in the dataset (`<name>.pos`), same order as arm_joints.
        self.feat = list(cfg.get("joint_feature_names") or self.arm)
        if len(self.feat) != len(self.arm):
            raise ValueError(f"joint_feature_names has {len(self.feat)} names, arm_joints {len(self.arm)}")
        self.gripper = str(p("gripper_joint"))
        self.grip_open, self.grip_close = float(p("grip_open")), float(p("grip_close"))
        self.grip_closed_below = float(p("grip_closed_below"))
        self.fps = int(cfg["fps"])
        self.task = os.environ.get("RECORD_TASK", "").strip() or str(cfg["task"])
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.environ.get("RECORD_NAME", "").strip())
        self.repo_id = f"{cfg['hf_namespace']}/{name}" if name else str(cfg["repo_id"])
        self.root = Path(cfg["root"]) / name if name else Path(cfg["root"])
        self.min_frames = int(cfg.get("min_frames", 15))
        self.pair_tol = float(cfg.get("pair_tol_s", 0.05))
        self.vcodec = str(cfg.get("vcodec", "libsvtav1"))
        self.extrinsics_file = str(cfg.get("camera_extrinsics_file", ""))
        self.primary = str(cfg["primary_cam"])
        cams = dict(cfg["cameras"])
        cams.update({f"{k}_depth": t for k, t in (cfg.get("depth_cameras") or {}).items()})
        self.cam_topics = cams
        if self.primary not in cams:
            raise ValueError(f"primary_cam {self.primary!r} not in cameras")

        self.pos = collections.defaultdict(collections.deque)  # joint -> (stamp, position) history
        self.cmd = collections.deque()                          # (stamp, arm command) history
        self.last_img, self.last_img_t, self.cam_info = {}, {}, {}
        self.voice_cmd = self._voice_cmd(str(p("voice_device"))) if p("voice") else None
        if p("voice") and not self.voice_cmd:
            self.get_logger().warn("voice: no spd-say / espeak found -> announcements only logged")
        self.lr, self.lr_err = None, None
        threading.Thread(target=self._load_lerobot, daemon=True).start()  # torch import takes seconds
        self.save_thread = None
        self.hist = {}      # secondary camera -> last few images, to pair with the primary
        self.skew = {}      # secondary camera -> recent stamp offsets to the primary (s)
        self.pending = collections.deque()  # (primary image, arrival time) awaiting secondaries
        self.stats = collections.Counter()  # per episode: "kept" + one count per skip reason
        self.t_first = self.t_last = None
        self.dataset, self.recording, self.frames = None, False, 0
        self._pressed = (False, False)
        self._buttons = (int(p("start_stop_button")), int(p("discard_button")))

        self.create_subscription(JointState, str(p("joint_states_topic")), self._on_joint_states, 10)
        self.create_subscription(JointState, str(p("action_topic")), self._on_action, 10)
        self.create_subscription(Joy, str(p("buttons_topic")), self._on_buttons, qos_profile_sensor_data)  # broadcaster publishes best_effort
        for key, topic in cams.items():
            self.create_subscription(Image, topic, lambda m, k=key: self._on_image(k, m), qos_profile_sensor_data)
            info = topic.rsplit("/", 1)[0] + "/camera_info"
            self.create_subscription(CameraInfo, info, lambda m, k=key: self.cam_info.setdefault(k, m),
                                     qos_profile_sensor_data)
        self.get_logger().info(f"recorder: {self.repo_id} at {self.root}, cams {cams} @ {self.fps} fps "
                               f"| X = start/stop, Y = discard")

    # --- inputs -----------------------------------------------------------------------------
    def _msg_time(self, msg):
        """header.stamp in s, or the reception time for an unstamped message."""
        t = stamp_s(msg)
        return t if t > 0.0 else 1e-9 * self.get_clock().now().nanoseconds

    def _on_joint_states(self, msg):
        t = self._msg_time(msg)
        for name, pos in zip(msg.name, msg.position):
            push(self.pos[name], t, float(pos))

    def _on_action(self, msg):
        cmd = dict(zip(msg.name, msg.position))
        if all(j in cmd for j in self.arm):
            push(self.cmd, self._msg_time(msg), [float(cmd[j]) for j in self.arm])

    def _on_buttons(self, msg):
        pressed = tuple(i < len(msg.buttons) and bool(msg.buttons[i]) for i in self._buttons)
        if pressed[0] and not self._pressed[0]:
            self.stop() if self.recording else self.start()
        if pressed[1] and not self._pressed[1]:
            self.discard()
        self._pressed = pressed

    def _on_image(self, key, msg):
        self.last_img[key] = msg
        self.last_img_t[key] = time.monotonic()
        if key != self.primary:
            self.hist.setdefault(key, collections.deque(maxlen=HIST_LEN)).append(msg)
        elif self.recording:
            self.pending.append((msg, time.monotonic()))
        if self.recording:
            self._flush()

    def _target(self, key, ps):
        """Expected stamp of `key`'s image for a primary stamped `ps` (learnt constant lag)."""
        est = self.skew.get(key)
        return ps + (float(np.median(est)) if est and len(est) >= 5 else 0.0)

    def _secondaries_in(self, ps):
        """True once every secondary has an image at or past its target: later ones can only be farther."""
        for key in self.cam_topics:
            if key == self.primary:
                continue
            h = self.hist.get(key)
            if not h or stamp_s(h[-1]) < self._target(key, ps):
                return False
        return True

    def _flush(self, force=False):
        """Commit pending primaries in order, each once its secondaries are in or after PAIR_WAIT_S."""
        now = time.monotonic()
        while self.pending:
            msg, t_arr = self.pending[0]
            if not (force or now - t_arr > PAIR_WAIT_S or self._secondaries_in(stamp_s(msg))):
                return
            self.pending.popleft()
            self._commit(msg)

    # --- dataset ----------------------------------------------------------------------------
    def _robot_values(self, t=None):
        """(action, observation) dicts in the lerobot naming at time t (None = latest samples), or None
        when the joint states do not cover t.

        observation: measured positions interpolated at t; action: last command sent at or before t."""
        meas = [value_at(self.pos.get(j), t) for j in self.arm]
        if any(m is None for m in meas):
            return None
        cmd = value_at(self.cmd, t, interp=False) or meas  # no command yet: hold the measured position
        grip = value_at(self.pos.get(self.gripper), t) if self.gripper in self.pos else self.grip_open
        if grip is None:
            return None
        grip_cmd = self.grip_close if grip < self.grip_closed_below else self.grip_open
        act = {**{f"{j}.pos": float(c) for j, c in zip(self.feat, cmd)}, "gripper.pos": grip_cmd}
        obs = {**{f"{j}.pos": m for j, m in zip(self.feat, meas)}, "gripper.pos": grip}
        return act, obs

    def _image(self, key, msg):
        return to_depth(msg) if key.endswith("_depth") else to_rgb(msg)

    def _load_lerobot(self):
        try:
            from lerobot.configs.video import DepthEncoderConfig, RGBEncoderConfig
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
            self.lr = dict(DepthEncoderConfig=DepthEncoderConfig, RGBEncoderConfig=RGBEncoderConfig,
                           LeRobotDataset=LeRobotDataset, build_dataset_frame=build_dataset_frame,
                           hw_to_dataset_features=hw_to_dataset_features)
            self.get_logger().info("recorder: lerobot loaded")
        except Exception as exc:
            self.lr_err = exc
            self.get_logger().error(f"recorder: lerobot import FAILED ({type(exc).__name__}: {exc})")

    def _open_dataset(self):
        lr = self.lr
        LeRobotDataset, DepthEncoderConfig, RGBEncoderConfig, hw_to_dataset_features = (
            lr["LeRobotDataset"], lr["DepthEncoderConfig"], lr["RGBEncoderConfig"], lr["hw_to_dataset_features"])
        joints = {f"{j}.pos": float for j in self.feat}
        joints["gripper.pos"] = float
        shapes = {k: self._image(k, self.last_img[k]).shape for k in self.cam_topics}
        features = {**hw_to_dataset_features(joints, "action", True),
                    **hw_to_dataset_features({**joints, **shapes}, "observation", True)}
        enc = dict(rgb_encoder=RGBEncoderConfig(vcodec=self.vcodec), depth_encoder=DepthEncoderConfig(),
                   image_writer_threads=8)  # PNGs written off the ROS callback
        if (self.root / "meta" / "episodes").is_dir():
            ds = LeRobotDataset.resume(self.repo_id, root=self.root, **enc)
            if int(ds.fps) != self.fps or any(
                    tuple(ds.features.get(k, {}).get("shape", ())) != tuple(f["shape"]) for k, f in features.items()):
                raise RuntimeError(f"existing dataset at {self.root} has another fps/features -> move it away")
            return ds
        return LeRobotDataset.create(self.repo_id, self.fps, features, root=self.root,
                                     robot_type=ROBOT_TYPE, use_videos=True, **enc)

    def _write_camera_meta(self):
        """meta/intrinsics.json + meta/extrinsics.json (sidecars: unknown keys in info.json break lerobot)."""
        extr = {}
        try:
            with open(self.extrinsics_file) as f:
                extr = {str(e["name_prefix"]): {k: e.get(k) for k in ("type", "pose", "offset", "fixture_orientation")}
                        for e in (yaml.safe_load(f) or []) if isinstance(e, dict) and "name_prefix" in e}
        except Exception as exc:
            self.get_logger().warn(f"camera extrinsics not read from {self.extrinsics_file!r} ({exc})")
        intr, ext = {}, {}
        for key, topic in self.cam_topics.items():
            if key.endswith("_depth"):
                continue  # depth is registered to its colour camera: same intrinsics and pose
            prefix = next((s[: -len("_camera")] for s in topic.strip("/").split("/") if s.endswith("_camera")), None)
            m = self.cam_info.get(key)
            intr[key] = {"camera": prefix, "topic": topic, "camera_info_topic": topic.rsplit("/", 1)[0] + "/camera_info",
                         **({"width": m.width, "height": m.height, "distortion_model": m.distortion_model,
                             "K": list(m.k), "D": list(m.d), "R": list(m.r), "P": list(m.p)} if m else {})}
            ext[key] = {"camera": prefix, **(extr.get(prefix) or {})}
        meta = Path(self.dataset.root) / "meta"
        with open(meta / "intrinsics.json", "w") as f:
            json.dump({"cameras": intr}, f, indent=2)
        with open(meta / "extrinsics.json", "w") as f:
            json.dump({"source": self.extrinsics_file, "frame": "robot base (as configured in the fixed-cameras file)",
                       "cameras": ext}, f, indent=2)

    def _commit(self, primary_msg):
        """Pair a primary image with the nearest-in-time image of every secondary and the robot state
        at its stamp, and add the frame."""
        build_dataset_frame = self.lr["build_dataset_frame"]
        ps = stamp_s(primary_msg)
        values = self._robot_values(ps)
        if values is None:
            self.stats["no joint states at the image stamp"] += 1
            newest = max((s[-1][0] for s in self.pos.values() if s), default=None)
            self.get_logger().warn(
                "frame skipped: no joint states within "
                f"{STATE_TOL_S}s of the image stamp (newest joint state "
                f"{'none' if newest is None else f'{1e3 * (newest - ps):+.0f} ms'}; cameras in time_domain global?)",
                throttle_duration_sec=2.0)
            return
        imgs, offsets = {self.primary: self._image(self.primary, primary_msg)}, {}
        for key in self.cam_topics:
            if key == self.primary:
                continue
            target = self._target(key, ps)
            best = min(self.hist.get(key, ()), key=lambda m: abs(stamp_s(m) - target), default=None)
            if best is None or abs(stamp_s(best) - target) > self.pair_tol:
                self.stats[f"no {key}" if best is None else f"{key} off by >{self.pair_tol}s"] += 1
                # nearest ~ +-1 period (67 ms at 15 fps): that image was lost; newest < 0: it came too late
                why = "none received" if best is None else (
                    f"nearest {1e3 * (stamp_s(best) - target):+.0f} ms, "
                    f"newest {1e3 * (stamp_s(self.hist[key][-1]) - target):+.0f} ms")
                self.get_logger().warn(f"frame skipped: no {key} image within {self.pair_tol}s of the primary ({why})",
                                       throttle_duration_sec=2.0)
                return
            imgs[key], offsets[key] = self._image(key, best), stamp_s(best) - ps
        for key, off in offsets.items():
            self.skew.setdefault(key, collections.deque(maxlen=60)).append(off)
        act, obs = values
        frame = {**build_dataset_frame(self.dataset.features, act, "action"),
                 **build_dataset_frame(self.dataset.features, {**obs, **imgs}, "observation"),
                 "task": self.task}
        self.dataset.add_frame(frame)
        self.frames += 1
        self.stats["kept"] += 1
        self.t_last = time.monotonic()
        self.t_first = self.t_first or self.t_last

    # --- episode control ----------------------------------------------------------------------
    def start(self):
        now = time.monotonic()
        stale = [k for k in self.cam_topics if now - self.last_img_t.get(k, -1e9) > CAM_STALE_S]
        why = ("lerobot still loading" if self.lr is None and self.lr_err is None else
               f"lerobot import failed ({self.lr_err})" if self.lr is None else
               "previous episode still saving" if self.save_thread and self.save_thread.is_alive() else
               f"no fresh image from {stale}" if stale else
               "joint states incomplete" if self._robot_values() is None else None)
        if why:
            self.get_logger().warn(f"EPISODE not started: {why}")
            self.say("Episode refused")
            return
        if self.dataset is None:
            try:
                self.dataset = self._open_dataset()
                self._write_camera_meta()
            except Exception as exc:
                self.get_logger().error(f"EPISODE not started: dataset open failed ({exc})")
                self.dataset = None
                return
        self.frames, self.recording = 0, True
        self.pending.clear()
        self.stats.clear()
        self.t_first = self.t_last = None
        self.get_logger().info(f"EPISODE {self.dataset.meta.total_episodes} RECORDING (task {self.task!r})")
        self.say(f"Recording episode {self.dataset.meta.total_episodes}")

    def stop(self):
        self.recording = False
        self._flush(force=True)
        self._log_stats()
        if self.frames >= 2 and self.t_last > self.t_first:
            real = (self.frames - 1) / (self.t_last - self.t_first)
            if abs(real - self.fps) > 0.1 * self.fps:
                self.get_logger().warn(f"cameras delivered {real:.1f} Hz but the dataset declares fps={self.fps} "
                                       f"-> replay speed off by {real / self.fps:.2f}x; fix the camera rate or fps")
        if self.frames < self.min_frames:
            self.get_logger().warn(f"EPISODE DISCARDED ({self.frames} frames < min_frames {self.min_frames})")
            self.say("Episode too short, discarded")
            self.dataset.clear_episode_buffer()
            return
        self.get_logger().info(f"EPISODE stopped ({self.frames} frames) -> saving in the background")
        self.say("End of episode")
        # The next start is refused until this ends, so the episode buffer is never shared.
        self.save_thread = threading.Thread(target=self._save, daemon=True)
        self.save_thread.start()

    def _save(self):
        t0 = time.monotonic()
        try:
            self.dataset.save_episode()
            self.get_logger().info(f"EPISODE SAVED in {time.monotonic() - t0:.1f}s "
                                   f"({self.dataset.meta.total_episodes} episodes)")
        except Exception as exc:
            self.get_logger().error(f"EPISODE SAVE FAILED ({type(exc).__name__}: {exc})")
            self.dataset.clear_episode_buffer()

    def discard(self):
        if not self.recording:
            self.get_logger().warn("discard ignored: no episode recording")
            return
        self.recording = False
        self.pending.clear()
        self._log_stats()
        self.dataset.clear_episode_buffer()
        self.get_logger().warn(f"EPISODE DISCARDED by the user ({self.frames} frames)")
        self.say("Episode discarded")

    def _log_stats(self):
        kept = self.stats["kept"]
        skips = {k: n for k, n in self.stats.items() if k != "kept"}
        total = kept + sum(skips.values())
        if not skips:
            self.get_logger().info(f"frames: {kept}/{total} kept")
            return
        detail = ", ".join(f"{k}: {n}" for k, n in sorted(skips.items(), key=lambda kv: -kv[1]))
        self.get_logger().warn(f"frames: {kept}/{total} kept ({100.0 * kept / total:.0f}%), skipped -> {detail}")

    @staticmethod
    def _voice_cmd(device):
        esp = shutil.which("espeak-ng") or shutil.which("espeak")
        if device and esp and shutil.which("aplay"):
            return f"{esp} --stdout {{text}} | aplay -q -D {shlex.quote(device)}"
        if shutil.which("spd-say"):
            return "spd-say {text}"
        return f"{esp} {{text}}" if esp else None

    def say(self, text):
        """Fire-and-forget announcement; never blocks the ROS callbacks."""
        if self.voice_cmd:
            subprocess.Popen(self.voice_cmd.format(text=shlex.quote(text)), shell=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def shutdown(self):
        if self.recording:
            self.stop()
        if self.save_thread is not None and self.save_thread.is_alive():
            print("recorder: waiting for the last episode to be saved...", flush=True)
            self.save_thread.join()
        if self.dataset is not None:
            self.dataset.finalize()
            print(f"recorder: dataset finalized ({self.dataset.meta.total_episodes} episodes)", flush=True)


def main():
    rclpy.init()
    node = RecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()  # finish the open episode and finalize the dataset
        node.destroy_node()
        rclpy.try_shutdown()

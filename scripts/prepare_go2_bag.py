"""Convert a real Go2 + ZED run (an MCAP rosbag from the Jetson) into this
pipeline's plain `data/raw/<name>/` dataset layout: rgb/, depth/, poses/,
camera.yaml, with matching stems.

The run comes from Go2-Jetson-Robot (dashboard "Record", or
`scripts/start.sh record <name>`): a folder `<date>_<time>_<name>/` holding
metadata.yaml and *.mcap. Copy it to the server, then:

  python scripts/prepare_go2_bag.py --bag /path/to/20261217_160000_lab1 \
      --out data/raw/go2_lab1

Add --min-move 0.25 --min-turn 15 to keep keyframes only (a frame each time
the camera moved 25 cm or turned 15 degrees). That cuts a few-minute run to
a few hundred frames, small enough to convert on the Jetson and send.

What is read:
  /zed/zed_node/rgb/color/rect/image/compressed   colour (JPEG, written as is)
  /zed/zed_node/rgb/color/rect/camera_info        intrinsics -> camera.yaml
  /zed/zed_node/depth/depth_registered            depth aligned to colour -> .npy metres
  /tf, /tf_static                                 camera pose per frame

Poses are real camera-to-world transforms looked up in the recorded TF tree:
world (map from slam_toolbox, else odom) -> base_link (Go2 driver) ->
zed_camera_link (ZED_MOUNT) -> the optical frame named in the depth header.
So unlike prepare_synthetic_dataset.py there is no zero-offset assumption,
but the result is only as right as ZED_MOUNT was when the run was recorded.

Use a config with depth.backend and pose.backend set to "reference"
(configs/pipeline_go2_real.yaml). Needs `pip install rosbags`.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import logging
import shutil
from pathlib import Path

import numpy as np

logger = logging.getLogger("prepare_go2_bag")

RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image/compressed"
INFO_TOPIC = "/zed/zed_node/rgb/color/rect/camera_info"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"
TF_TOPICS = ("/tf", "/tf_static")


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Hamilton quaternion [x, y, z, w] -> 3x3 rotation matrix."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:  # take the short way round
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def to_matrix(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(q)
    T[:3, 3] = t
    return T


class TfTree:
    """The recorded TF tree. lookup() gives target_T_source at a time."""

    def __init__(self, max_gap_s: float = 0.2):
        self.max_gap_ns = int(max_gap_s * 1e9)
        self.static: dict[str, tuple[str, np.ndarray]] = {}
        self._dyn: dict[str, tuple[str, list]] = {}
        self.dynamic: dict[str, tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}

    def add(self, transforms, static: bool) -> None:
        for tr in transforms:
            child = tr.child_frame_id.lstrip("/")
            parent = tr.header.frame_id.lstrip("/")
            p, r = tr.transform.translation, tr.transform.rotation
            t = np.array([p.x, p.y, p.z], dtype=np.float64)
            q = np.array([r.x, r.y, r.z, r.w], dtype=np.float64)
            if static:
                self.static[child] = (parent, to_matrix(t, q))
            else:
                self._dyn.setdefault(child, (parent, []))[1].append((stamp_ns(tr.header.stamp), t, q))

    def finalize(self) -> None:
        for child, (parent, rows) in self._dyn.items():
            rows.sort(key=lambda r: r[0])
            self.dynamic[child] = (parent, np.array([r[0] for r in rows], dtype=np.int64),
                                   np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
        self._dyn.clear()

    def frames(self) -> set[str]:
        names = set(self.static) | set(self.dynamic)
        names |= {p for p, _ in self.static.values()} | {v[0] for v in self.dynamic.values()}
        return names

    def _edge(self, child: str, t: int):
        """(parent, parent_T_child) at time t, or None if child has no parent or no sample near t."""
        # A moving edge wins over a fixed one for the same child: the Go2 URDF has fixed
        # map->odom->base_link joints that robot_state_publisher puts on /tf_static, while the
        # real motion of those edges is on /tf.
        if child not in self.dynamic:
            return self.static.get(child)
        parent, times, ts, qs = self.dynamic[child]
        i = int(np.searchsorted(times, t))
        if i < len(times) and times[i] == t:
            return parent, to_matrix(ts[i], qs[i])
        if 0 < i < len(times) and times[i] - times[i - 1] <= self.max_gap_ns:
            t0, t1 = times[i - 1], times[i]
            a = (t - t0) / (t1 - t0)
            return parent, to_matrix(ts[i - 1] + a * (ts[i] - ts[i - 1]), slerp(qs[i - 1], qs[i], a))
        # Outside the recorded span, or inside a gap in it: the nearest sample, if close enough.
        cands = [j for j in (i - 1, i) if 0 <= j < len(times)]
        j = min(cands, key=lambda k: abs(int(times[k]) - t))
        if abs(int(times[j]) - t) > self.max_gap_ns:
            return None
        return parent, to_matrix(ts[j], qs[j])

    def lookup(self, target: str, source: str, t: int) -> np.ndarray | None:
        T = np.eye(4)
        frame, seen = source, set()
        while frame != target:
            if frame in seen:
                return None
            seen.add(frame)
            edge = self._edge(frame, t)
            if edge is None:
                return None
            frame, parent_T_child = edge
            T = parent_T_child @ T
        return T


def depth_to_metres(msg) -> np.ndarray:
    """sensor_msgs/Image depth (32FC1 metres or 16UC1 mm) -> float32 metres, 0 where invalid."""
    raw = np.asarray(msg.data, dtype=np.uint8).tobytes()
    if msg.encoding == "32FC1":
        d = np.frombuffer(raw, dtype=">f4" if msg.is_bigendian else "<f4")
        d = d.reshape(msg.height, msg.step // 4)[:, : msg.width].astype(np.float32)
    elif msg.encoding in ("16UC1", "mono16"):
        d = np.frombuffer(raw, dtype=">u2" if msg.is_bigendian else "<u2")
        d = d.reshape(msg.height, msg.step // 2)[:, : msg.width].astype(np.float32) / 1000.0
    else:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    d = np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)
    return d


def image_suffix(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    raise ValueError("compressed colour image is neither JPEG nor PNG")


def nearest(sorted_ns: list[int], t: int, tol_ns: int) -> int | None:
    i = bisect.bisect_left(sorted_ns, t)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(sorted_ns) and abs(sorted_ns[j] - t) <= tol_ns:
            if best is None or abs(sorted_ns[j] - t) < abs(best - t):
                best = sorted_ns[j]
    return best


def moved_enough(last: np.ndarray | None, T: np.ndarray, min_move: float, min_turn_deg: float) -> bool:
    """Keyframe test: has the camera moved min_move metres or turned min_turn_deg since the last kept frame?
    Both thresholds 0 means every frame passes."""
    if last is None or (min_move <= 0 and min_turn_deg <= 0):
        return True
    if min_move > 0 and np.linalg.norm(T[:3, 3] - last[:3, 3]) >= min_move:
        return True
    if min_turn_deg > 0:
        R = last[:3, :3].T @ T[:3, :3]
        angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))
        if angle >= min_turn_deg:
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True, type=Path, help="run folder with metadata.yaml and *.mcap")
    ap.add_argument("--out", required=True, type=Path, help="data/raw/<name> dir to create")
    ap.add_argument("--world", default="auto", help="world frame: map, odom, or auto (map if recorded, else odom)")
    ap.add_argument("--min-interval", type=float, default=0.2,
                    help="seconds between kept frames (0 keeps every depth frame)")
    ap.add_argument("--min-move", type=float, default=0.0,
                    help="keyframes only: keep a frame once the camera moved this far, m (0 = off)")
    ap.add_argument("--min-turn", type=float, default=0.0,
                    help="keyframes only: or once it turned this much, degrees (0 = off)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = all)")
    ap.add_argument("--tf-max-gap", type=float, default=0.2,
                    help="longest gap between TF samples to interpolate across, s. The Go2's odom->base_link "
                         "arrives over WebRTC in bursts about 1 s apart, so real runs need about 1.5")
    ap.add_argument("--sync-tol", type=float, default=0.03, help="max colour/depth stamp difference, s")
    ap.add_argument("--rgb-topic", default=RGB_TOPIC)
    ap.add_argument("--info-topic", default=INFO_TOPIC)
    ap.add_argument("--depth-topic", default=DEPTH_TOPIC)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    from rosbags.highlevel import AnyReader  # imported here so the helpers above need no rosbags
    from rosbags.typesys import Stores, get_typestore

    if args.out.exists() and any(args.out.iterdir()):
        logger.error("%s exists and is not empty; pick a new --out", args.out)
        return 1
    rgb_out, depth_out, poses_out, staging = (args.out / d for d in ("rgb", "depth", "poses", ".rgb_all"))
    for d in (rgb_out, depth_out, poses_out, staging):
        d.mkdir(parents=True, exist_ok=True)

    tf = TfTree(max_gap_s=args.tf_max_gap)
    info = None
    rgb: dict[int, Path] = {}
    with AnyReader([args.bag], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as reader:
        topics = {c.topic for c in reader.connections}
        for need in (args.rgb_topic, args.info_topic, args.depth_topic, "/tf"):
            if need not in topics:
                logger.error("topic %s is not in the bag; it has: %s", need, ", ".join(sorted(topics)))
                return 1

        # Pass 1: TF, intrinsics and colour frames (small JPEGs, staged on disk).
        first = [c for c in reader.connections if c.topic in (*TF_TOPICS, args.info_topic, args.rgb_topic)]
        for conn, _, raw in reader.messages(connections=first):
            msg = reader.deserialize(raw, conn.msgtype)
            if conn.topic in TF_TOPICS:
                tf.add(msg.transforms, static=conn.topic == "/tf_static")
            elif conn.topic == args.info_topic:
                info = info or msg
            else:
                data = np.asarray(msg.data, dtype=np.uint8).tobytes()
                t = stamp_ns(msg.header.stamp)
                path = staging / f"{t}{image_suffix(data)}"
                path.write_bytes(data)
                rgb[t] = path
        tf.finalize()
        if info is None or not rgb:
            logger.error("no camera_info or no colour frames in the bag")
            return 1

        world = args.world
        if world == "auto":
            world = "map" if "map" in tf.frames() else "odom"
        if world not in tf.frames():
            logger.error("frame %s is not in the recorded TF tree (frames: %s)", world, sorted(tf.frames()))
            return 1
        logger.info("world frame: %s, %d colour frames", world, len(rgb))

        # Pass 2: depth frames, each paired with the colour frame of the same stamp and a pose.
        rgb_ns = sorted(rgb)
        tol = int(args.sync_tol * 1e9)
        min_gap = int(args.min_interval * 1e9)
        rows, last_kept, last_pose = [], None, None
        skipped = {"no colour": 0, "no pose": 0, "spacing": 0, "not moved": 0}
        depth_conns = [c for c in reader.connections if c.topic == args.depth_topic]
        for conn, _, raw in reader.messages(connections=depth_conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t = stamp_ns(msg.header.stamp)
            if last_kept is not None and t - last_kept < min_gap:
                skipped["spacing"] += 1
                continue
            match = nearest(rgb_ns, t, tol)
            if match is None:
                skipped["no colour"] += 1
                continue
            T = tf.lookup(world, msg.header.frame_id.lstrip("/"), t)
            if T is None:
                skipped["no pose"] += 1
                continue
            if not moved_enough(last_pose, T, args.min_move, args.min_turn):
                skipped["not moved"] += 1
                continue
            depth = depth_to_metres(msg)
            if (depth.shape[1], depth.shape[0]) != (info.width, info.height):
                logger.error("depth is %dx%d but camera_info is %dx%d", depth.shape[1], depth.shape[0],
                             info.width, info.height)
                return 1
            stem = f"{len(rows):06d}"
            src = rgb[match]
            shutil.move(src, rgb_out / f"{stem}{src.suffix}")
            np.save(depth_out / f"{stem}.npy", depth)
            np.savetxt(poses_out / f"{stem}.txt", T)
            rows.append((stem, t, match, *T[:3, 3]))
            last_kept, last_pose = t, T
            if args.max_frames and len(rows) >= args.max_frames:
                break

    shutil.rmtree(staging)
    K = info.k
    (args.out / "camera.yaml").write_text(
        f"# from {args.info_topic} in {args.bag.name}; poses are {world} <- camera optical frame\n"
        f"fx: {K[0]}\nfy: {K[4]}\ncx: {K[2]}\ncy: {K[5]}\nwidth: {info.width}\nheight: {info.height}\n")
    with open(args.out / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "depth_stamp_ns", "rgb_stamp_ns", "x", "y", "z"])
        w.writerows(rows)

    logger.info("wrote %d frames to %s; skipped %s", len(rows), args.out, skipped)
    if len(rows) < 2:
        logger.error("only %d frame(s) written: check TF (map/odom -> base_link -> zed) in the bag", len(rows))
        return 1
    path_len = float(np.sum(np.linalg.norm(np.diff(np.array([r[3:] for r in rows]), axis=0), axis=1)))
    logger.info("camera path length %.2f m", path_len)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

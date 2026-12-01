"""Map frame <-> Isaac Sim world frame, for driving the simulated Go2 along a
navigation plan.

Three frames are involved:

  scan    the frame the dataset's camera poses are in. For a Replica scene
          (scripts/prepare_replica_dataset.py) this is the Replica mesh frame
          of the NICE-SLAM poses; for a scene recorded in the sim it is the
          sim world frame itself.
  map     the frame the scene graph, voxel map and A* waypoints are in: the
          scan frame after gravity alignment,
              p_map = T_align @ p_scan
          with T_align from data/processed/<scene>/gravity_alignment.json.
  sim     the Isaac Sim world frame the robot's odometry reports. A Replica
          scan is loaded levelled and with its floor at z = 0
          (isaac-go2-ros2 env/sim_env.py create_replica_env):
              p_sim = R(orient) @ p_scan + (0, 0, floor_clearance - floor_z)
          with orient / floor_z from that repo's cfg/replica_scenes.yaml.
          For a scene recorded in the sim, p_sim = p_scan.

So  p_sim = T_scan_to_sim @ inv(T_align) @ p_map.

isaac-go2-ros2's waypoint_follower.py takes an `--alignment` JSON and computes
p_sim = inv(transform) @ p_map, because it was written for sim-recorded scenes
where the gravity alignment alone is the whole story. write_follower_alignment()
therefore writes transform = inv(T_map_to_sim), which makes the follower
correct for Replica scenes too, without changing it.

Using T_align alone for a Replica scene drives the robot to the wrong place:
room_2's scan is tilted 8.7 deg, which puts waypoints ~0.3 m or more off.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

# isaac-go2-ros2's create_replica_env() default: the scan is lifted this far
# above the hidden ground plane so the two don't z-fight.
REPLICA_FLOOR_CLEARANCE = 0.002

DEFAULT_REPLICA_MANIFEST = "/home/ravindu/isaac_ws/src/isaac-go2-ros2/cfg/replica_scenes.yaml"

_REPLICA_NAME = re.compile(r"(?:^|_)((?:room|office)_\d|apartment_\d)(?:_|$)")


def replica_scene_from_name(name: str) -> str | None:
    """replica_room_2_final -> room_2; anything without a Replica scene name -> None."""
    m = _REPLICA_NAME.search(name)
    return m.group(1) if m and name.startswith("replica") else None


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def load_replica_scene_cfg(manifest_path: str | Path, scene: str) -> dict:
    import yaml

    manifest = yaml.safe_load(Path(manifest_path).read_text())
    if scene not in manifest:
        raise KeyError(f"Replica scene {scene!r} not in {manifest_path} (has: {', '.join(manifest)})")
    return manifest[scene]


def replica_scan_to_sim(scene_cfg: dict, floor_clearance: float = REPLICA_FLOOR_CLEARANCE) -> np.ndarray:
    """4x4 transform from the Replica mesh frame to the sim world frame, as
    create_replica_env() places the scan (translate op applied after orient)."""
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_matrix(scene_cfg.get("orient") or (1.0, 0.0, 0.0, 0.0))
    T[2, 3] = floor_clearance - float(scene_cfg["floor_z"])
    return T


def load_gravity_alignment(scene_dir: str | Path) -> np.ndarray:
    path = Path(scene_dir) / "gravity_alignment.json"
    if not path.exists():
        return np.eye(4)
    T = np.asarray(json.loads(path.read_text())["transform"], dtype=float)
    assert T.shape == (4, 4), f"bad transform shape {T.shape} in {path}"
    return T


def map_to_sim_transform(T_align: np.ndarray, T_scan_to_sim: np.ndarray | None = None) -> np.ndarray:
    T_scan_to_sim = np.eye(4) if T_scan_to_sim is None else T_scan_to_sim
    return T_scan_to_sim @ np.linalg.inv(T_align)


def scene_map_to_sim(
    scene_dir: str | Path,
    replica_scene: str | None = None,
    manifest_path: str | Path = DEFAULT_REPLICA_MANIFEST,
) -> np.ndarray:
    """T_map_to_sim for a processed scene. replica_scene=None: a scene recorded
    in the sim (scan frame == sim frame)."""
    T_align = load_gravity_alignment(scene_dir)
    T_scan_to_sim = None
    if replica_scene:
        T_scan_to_sim = replica_scan_to_sim(load_replica_scene_cfg(manifest_path, replica_scene))
    return map_to_sim_transform(T_align, T_scan_to_sim)


def apply(T: np.ndarray, points) -> np.ndarray:
    points = np.atleast_2d(np.asarray(points, dtype=float))
    return points @ T[:3, :3].T + T[:3, 3]


def write_follower_alignment(T_map_to_sim: np.ndarray, out_path: str | Path, **info) -> Path:
    """Writes the JSON waypoint_follower.py --alignment reads (it applies
    inv(transform) to map points, so transform = inv(T_map_to_sim))."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "transform": np.linalg.inv(T_map_to_sim).tolist(),
        "map_to_sim": T_map_to_sim.tolist(),
        "note": "transform = sim -> map (waypoint_follower.py applies its inverse to map points); "
                "written by navigation/sim_alignment.py",
        **info,
    }, indent=2))
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_dir", required=True, help="data/processed/<scene> (holds gravity_alignment.json)")
    ap.add_argument("--replica_scene", default="auto",
                    help="Replica scene loaded in the sim (room_2, office_0, ...); 'auto' = from the scene "
                         "dir's name, 'none' = a scene recorded in the sim")
    ap.add_argument("--manifest", default=DEFAULT_REPLICA_MANIFEST, help="isaac-go2-ros2 cfg/replica_scenes.yaml")
    ap.add_argument("--out", required=True, help="alignment JSON for waypoint_follower.py --alignment")
    ap.add_argument("--sim_to_map", type=float, nargs=2, metavar=("X", "Y"),
                    help="also print this sim floor point in the map frame (for the A* start)")
    args = ap.parse_args()

    scene_dir = Path(args.scene_dir)
    replica = args.replica_scene
    if replica == "auto":
        replica = replica_scene_from_name(scene_dir.name)
    elif replica == "none":
        replica = None

    T = scene_map_to_sim(scene_dir, replica, args.manifest)
    write_follower_alignment(T, args.out, scene=scene_dir.name, replica_scene=replica)
    if args.sim_to_map:
        p = apply(np.linalg.inv(T), [[args.sim_to_map[0], args.sim_to_map[1], 0.0]])[0]
        print(f"{p[0]:.3f} {p[1]:.3f} 0.0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

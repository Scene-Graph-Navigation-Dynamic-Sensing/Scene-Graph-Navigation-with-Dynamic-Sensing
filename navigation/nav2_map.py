"""Scene-graph voxel map -> Nav2 static map (map_server PGM + YAML), in the
Isaac Sim world frame the robot's ground-truth TF uses.

The points are moved to the sim frame first (navigation/sim_alignment.py:
gravity alignment, plus the Replica scan pose for Replica scenes) and binned
there, so the grid needs no rotation afterwards. A cell is occupied when at
least `occ_threshold` voxel points fall in it between `min_height` and
`max_height`. No robot-radius dilation: Nav2's inflation layer does that.

Threshold: the voxel map has 1 cm voxels, so a 5 cm cell of a flat surface
holds about 25 points (one layer). The A* planner's occ_threshold of 100
(configs/pipeline.yaml) needs a column about 40 cm tall and drops low flat
furniture: in go2_room_0 it kept 9 % of the coffee table's cells. The default
here, 10, keeps 85 % of them, with open floor still at 0.

    python -m navigation.nav2_map --scene_graph outputs/scene_graphs/<scene>.pkl \
        --scene_dir data/processed/<scene> --out <dir> [--replica room_0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from navigation.sim_alignment import apply, replica_scene_from_name, scene_map_to_sim

DEFAULT_OCC_THRESHOLD = 10


def occupancy_grid(points: np.ndarray, resolution: float = 0.05, min_height: float = 0.2,
                   max_height: float = 1.4, occ_threshold: int = DEFAULT_OCC_THRESHOLD,
                   margin: float = 0.25) -> tuple[np.ndarray, tuple[float, float]]:
    """Bins (N, 3) points into an occupancy grid.

    Returns (grid, origin): grid[row, col] is True when occupied, row = y and
    col = x, row 0 at the lowest y; origin = (x, y) of cell (0, 0)'s corner.
    The grid spans all points plus `margin` on each side.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("points must be a non-empty (N, 3) array")
    lo = points[:, :2].min(0) - margin
    hi = points[:, :2].max(0) + margin
    cols, rows = (np.ceil((hi - lo) / resolution).astype(int) + 1)
    band = points[(points[:, 2] >= min_height) & (points[:, 2] <= max_height)]
    ij = np.floor((band[:, :2] - lo) / resolution).astype(int)
    counts = np.zeros((rows, cols), dtype=np.int32)
    np.add.at(counts, (ij[:, 1], ij[:, 0]), 1)
    return counts >= occ_threshold, (float(lo[0]), float(lo[1]))


def write_nav2_map(grid: np.ndarray, origin: tuple[float, float], resolution: float,
                   out_dir: str | Path, name: str = "map") -> Path:
    """Writes <name>.pgm and <name>.yaml for nav2_map_server (trinary: 0 =
    occupied, 254 = free). Returns the YAML path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img = np.where(grid, 0, 254).astype(np.uint8)[::-1]   # PGM's first row is the highest y
    h, w = img.shape
    with open(out_dir / f"{name}.pgm", "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode())
        f.write(img.tobytes())
    yaml_path = out_dir / f"{name}.yaml"
    yaml_path.write_text(
        f"image: {name}.pgm\nmode: trinary\nresolution: {resolution}\n"
        f"origin: [{origin[0]:.4f}, {origin[1]:.4f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return yaml_path


def load_voxel_points(scene_graph_pkl: str | Path) -> np.ndarray:
    """The scene graph's persisted voxel map as (N, 3) points, map frame."""
    from navigation.voxel_map import PersistedVoxelMap
    from scene_graph.storage.serializer import load_scene_graph

    data = load_scene_graph(scene_graph_pkl)
    vm = PersistedVoxelMap.from_dict(data.get("voxel_map"))
    return np.asarray(vm.index_to_point(list(vm.indexes_colors_mapping_dict.keys())), dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_graph", required=True, help="outputs/scene_graphs/<scene>.pkl (with voxel_map)")
    ap.add_argument("--scene_dir", required=True, help="data/processed/<scene> (holds gravity_alignment.json)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--name", default="map", help="file stem (default map -> map.pgm, map.yaml)")
    ap.add_argument("--replica", default=None,
                    help="Replica scan loaded in the sim (room_0, ...); default: from the scene name, "
                         "none for scenes recorded in the sim")
    ap.add_argument("--resolution", type=float, default=0.05)
    ap.add_argument("--min_height", type=float, default=0.2)
    ap.add_argument("--max_height", type=float, default=1.4)
    ap.add_argument("--occ_threshold", type=int, default=DEFAULT_OCC_THRESHOLD)
    args = ap.parse_args()

    replica = args.replica or replica_scene_from_name(Path(args.scene_dir).name)
    T = scene_map_to_sim(args.scene_dir, replica)
    points = apply(T, load_voxel_points(args.scene_graph))
    grid, origin = occupancy_grid(points, args.resolution, args.min_height, args.max_height, args.occ_threshold)
    path = write_nav2_map(grid, origin, args.resolution, args.out, args.name)
    info = {"scene_graph": str(args.scene_graph), "replica": replica, "map_to_sim": T.tolist(),
            "occ_threshold": args.occ_threshold, "occupied_cells": int(grid.sum()), "shape": list(grid.shape)}
    (Path(args.out) / f"{args.name}_info.json").write_text(json.dumps(info, indent=1))
    print(f"{path}: {grid.shape[1]} x {grid.shape[0]} cells, origin {origin[0]:.3f} {origin[1]:.3f}, "
          f"occupied {int(grid.sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

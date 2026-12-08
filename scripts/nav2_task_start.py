#!/usr/bin/env python3
"""
nav2_task_start.py — Start Nav2 in the sim with a scene graph's map.
=====================================================================
scripts/sim_go_to.sh --nav2 calls it once before the task:

    python scripts/nav2_task_start.py RUN SCENE_GRAPH SCENE_DIR REPLICA [GRID_NPZ]

It writes Nav2's map in the sim frame to <shared>/<RUN>_nav2/map.yaml and
starts go2_nav2.launch.py with the explorer's Nav2 settings
(scripts/sim_explore.py Nav2). The map is the exploration grid when GRID_NPZ
is given (sim_explore.py's grid.npz: free / occupied / unknown, built from
live depth), else the scene graph's voxel points 0.2-1.4 m high
(navigation/nav2_map.py). The voxel map marks most of the armchair corner of
room_0 occupied (depth noise between objects), so Nav2 cannot plan out of it;
the exploration grid keeps that floor free. REPLICA: the Replica scan loaded
in the sim, or "auto" (from the scene name; none for scenes recorded in the
sim). Exit 0 when Nav2 is active.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from navigation.exploration import ExplorationGrid  # noqa: E402
from scripts.sim_explore import Nav2  # noqa: E402


def main() -> int:
    run, sg, scene_dir, replica = sys.argv[1:5]
    grid_npz = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None
    nav2 = Nav2(run)
    if grid_npz:
        g = np.load(grid_npz)
        grid = ExplorationGrid(origin=tuple(g["origin"]), resolution=float(g["resolution"]),
                               logodds=g["logodds"], close_seen=g["close_seen"])
        nav2.write_map(grid, 0)
        for ext in ("yaml", "_info.json"):    # go2_nav2.launch.py reads <map>_info.json too
            sep = "." if ext == "yaml" else ""
            (nav2.dir / f"map{sep}{ext}").write_text((nav2.dir / f"map_00{sep}{ext}").read_text())
        print(f"Nav2 map: exploration grid {grid_npz}")
    else:
        cmd = [sys.executable, "-m", "navigation.nav2_map", "--scene_graph", sg, "--scene_dir", scene_dir,
               "--out", str(nav2.dir), "--name", "map"] + ([] if replica == "auto" else ["--replica", replica])
        subprocess.run(cmd, check=True)
    ok = nav2.start(f"{nav2.c_dir}/map.yaml")
    print(f"Nav2 {'active' if ok else 'did not come up'}; log {nav2.dir / 'nav2.log'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

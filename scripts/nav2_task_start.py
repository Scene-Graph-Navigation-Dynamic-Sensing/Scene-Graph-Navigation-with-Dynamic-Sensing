#!/usr/bin/env python3
"""
nav2_task_start.py — Start Nav2 in the sim with a scene graph's map.
=====================================================================
scripts/sim_go_to.sh --nav2 calls it once before the task:

    python scripts/nav2_task_start.py RUN SCENE_GRAPH SCENE_DIR REPLICA

It writes the scene graph's occupancy map in the sim frame
(navigation/nav2_map.py: voxel points 0.2-1.4 m high) to
<shared>/<RUN>_nav2/map.{pgm,yaml} and starts go2_nav2.launch.py with the
explorer's Nav2 settings (scripts/sim_explore.py Nav2). REPLICA: the Replica
scan loaded in the sim, or "auto" (from the scene name; none for scenes
recorded in the sim). Exit 0 when Nav2 is active.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.sim_explore import Nav2  # noqa: E402


def main() -> int:
    run, sg, scene_dir, replica = sys.argv[1:5]
    nav2 = Nav2(run)
    cmd = [sys.executable, "-m", "navigation.nav2_map", "--scene_graph", sg, "--scene_dir", scene_dir,
           "--out", str(nav2.dir), "--name", "map"] + ([] if replica == "auto" else ["--replica", replica])
    subprocess.run(cmd, check=True)
    ok = nav2.start(f"{nav2.c_dir}/map.yaml")
    print(f"Nav2 {'active' if ok else 'did not come up'}; log {nav2.dir / 'nav2.log'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

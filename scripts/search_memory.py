#!/usr/bin/env python3
"""
search_memory.py — Update the scene graph from what the robot saw during a search.
==================================================================================
scripts/sim_go_to.sh --search N --dynamic calls this after each place. It feeds
every recording of the search so far (Nav2 walks and look-arounds, recorded with
depth) to the change detection (dynamic_updates/covis_gate, run_covis_live.py)
against the memory the search started from, and gets back an updated scene
graph: objects removed, moved or added, relations rebuilt.

    python scripts/search_memory.py --config CFG --memory SCENE --target vase \\
        --recordings DIR [DIR ...] --name SCENE_dyn_3 --out_json update.json

Steps:
  1. recordings -> data/raw/<name> (scripts/explore_to_dataset.build_dataset)
  2. run_static_scene_graph.py --pose_only -> data/processed/<name>
  3. run_covis_live.py --memory SCENE --rate 0 -> outputs/scene_graphs/<name>.pkl
  4. update.json: removed / moved / added, and for the target class: where the
     memory's instance is now (moved_to), whether it is gone (removed), and any
     new instance of that class (added, with its centroid in the map frame).

The memory itself is not touched; the next place is planned on <name>.pkl.
Exit 0 with update.json written, 1 on a failed step.

With --server DIR (a running dynamic_updates/covis_gate/online/covis_server.py), step 3 goes to the
server instead of a new process: only these recordings are sent, the server keeps everything earlier
in the search. --ingest_only sends them without deciding (no update.json; used right after a walk,
so they are processed while the robot looks around). --recordings may then be empty: decide only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.explore_to_dataset import build_dataset  # noqa: E402


def run(cmd: list[str], log: Path) -> int:
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        return subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode


def target_changes(summary: dict, scene: dict, target: str, target_nodes=()) -> dict:
    """What happened to the target class: summary = run_covis_live's summary.json,
    scene = the updated scene graph (load_scene_graph)."""
    final = summary.get("final", {})
    labels = final.get("labels", {})
    moved = final.get("moved", {})
    nodes = scene["scene_graph"].object_nodes
    cents = scene.get("node_centroids", {})
    t = target.lower()
    mem = [k for k in labels if (k in target_nodes if target_nodes else k.rsplit("_", 1)[0].lower() == t)]
    # (a target that is missing has no label, but its class still names a new sighting of it)
    names = {t} | {k.rsplit("_", 1)[0].lower() for k in [*mem, *target_nodes]}
    added = [k for k in final.get("added", []) if k in nodes and any(n in nodes[k].node_class.lower() for n in names)]
    # a removal once committed stays: later far views of the empty place can push the belief back up
    # (seen in room_0: the sideboard from 3 m read as "present" again), the target is still not there
    objs = summary.get("objects", {})
    gone = [k for k in mem if labels.get(k) == "removed" or objs.get(k, {}).get("committed") == "absent"]
    return {
        "memory_instances": {k: ("removed" if k in gone else labels[k]) for k in mem},
        "moved_to": {k: moved[k] for k in mem if k in moved},
        "target_removed": gone,
        "target_added": {k: [round(float(v), 3) for v in cents[k]] for k in added if cents.get(k) is not None},
    }


def ask_server(server: Path, req: dict, wait_s: float = 900) -> dict | None:
    """Write a request for covis_server.py; wait for its answer unless wait_s is 0."""
    name = f"req_{time.time_ns()}.json"
    tmp = server / (name + ".tmp")
    tmp.write_text(json.dumps(req))
    tmp.rename(server / name)
    if not wait_s:
        return None
    res, end = server / name.replace("req_", "res_", 1), time.time() + wait_s
    while not res.exists():
        if time.time() > end:
            return {"ok": False, "error": f"no answer from the server in {wait_s:.0f} s"}
        time.sleep(0.5)
    return json.loads(res.read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--memory", required=True, help="scene name of the memory (outputs/scene_graphs/<memory>.pkl)")
    ap.add_argument("--target", required=True, help="class looked for, e.g. vase")
    ap.add_argument("--target_nodes", nargs="*", default=[], help="its memory nodes; default: all of its class")
    ap.add_argument("--recordings", nargs="*", default=[], type=Path)
    ap.add_argument("--server", type=Path, help="request folder of a running covis_server.py")
    ap.add_argument("--ingest_only", action="store_true", help="with --server: send, do not decide")
    ap.add_argument("--name", required=True, help="scene name of the update")
    ap.add_argument("--out_json", required=True, type=Path)
    ap.add_argument("--raw_root", default=os.environ.get("SEARCH_RAW_ROOT", str(REPO / "data" / "raw")))
    args = ap.parse_args()

    t0 = time.time()
    log = args.out_json.with_suffix(".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    recs = [r for r in args.recordings if (r / "frames.csv").exists() and (r / "depth").is_dir()]
    if not recs and not (args.server and not args.ingest_only):
        print("no recordings with depth")
        return 1
    timing = {"frames": 0}
    if recs:
        raw = Path(args.raw_root) / args.name
        n, kept = build_dataset(recs, raw, min_move=0.05, min_turn=5.0, source="search recordings")
        timing.update(dataset_s=round(time.time() - t0, 1), frames=kept)

        t = time.time()
        if run([sys.executable, "scripts/run_static_scene_graph.py", "--config", args.config, "--scene_name", args.name,
                "--source", str(raw), "--pose_only"], log):
            print(f"pose_only failed; see {log}")
            return 1
        timing["pose_only_s"] = round(time.time() - t, 1)

    t = time.time()
    if args.server:
        req = {"dataset_dir": f"data/processed/{args.name}" if recs else None}
        if args.ingest_only:
            ask_server(args.server, req, wait_s=0)
            print(json.dumps({"sent": args.name, "timing": timing}))
            return 0
        ans = ask_server(args.server, {**req, "name": args.name})
        if not ans.get("ok"):
            print(f"change detection server: {ans.get('error')}")
            return 1
        timing["server"] = {k: ans.get(k) for k in ("push", "after_last_keyframe_s", "seconds")}
    elif run([sys.executable, "dynamic_updates/covis_gate/online/run_covis_live.py", "--config", args.config,
              "--memory", args.memory, "--dataset_dir", f"data/processed/{args.name}", "--scene_name", args.name,
              "--rate", "0"], log):
        print(f"change detection failed; see {log}")
        return 1
    timing["change_detection_s"] = round(time.time() - t, 1)

    from scene_graph.storage.serializer import load_scene_graph
    summary = json.loads((REPO / "outputs" / "covis_live" / args.name / "summary.json").read_text())
    pkl = REPO / "outputs" / "scene_graphs" / f"{args.name}.pkl"
    scene = load_scene_graph(pkl)
    final = summary.get("final", {})
    out = {"graph": str(pkl), "recordings": [str(r) for r in recs],
           "removed": final.get("removed", []), "moved": final.get("moved", {}), "added": final.get("added", []),
           "target": args.target, **target_changes(summary, scene, args.target, args.target_nodes),
           "timing": {**timing, "total_s": round(time.time() - t0, 1)}}
    args.out_json.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("removed", "moved", "added", "moved_to", "timing")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

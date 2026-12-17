#!/usr/bin/env python3
"""H3 / E3 of docs/research_plan_unrecognised_changes.md in Isaac Sim (Replica room_0, Go2 + ZED):
do the recognition-free change hypotheses help the robot find an object that moved without being recognised?

Per layout (seeded):
  1. a fresh sim (docker restart): every object home, the Go2 at its spawn S
  2. the targets are moved to random free floor spots (cfg/sim.yaml object_mover; the robot at S keeps them away)
  3. the new visit: a short Nav2 exploration from S (sim_explore.py --max_rounds, depth kept)
  4. its recordings -> data/raw -> run_static_scene_graph --pose_only (sim depth and poses) -> covis against the
     memory with hypotheses (run_covis_update.py --set hypotheses=true + --covis settings)
  5. for every target, both conditions, each from a fresh sim with the layout placed again (the Go2 at S): scripts/sim_go_to.sh "find the <class>"
     --search N --nav2 --target <class> on the updated graph; TASK_LLM=ollama, TASK_HYPOTHESES 0 or 1
Success: the search reports FOUND within --success_m of the target's true position (from the mover). Path: metres
walked by the Go2's odometry during the search. Results: <out>/results.jsonl (one line per search; a rerun skips
what is there), report with tests: --report.

    python evaluation/dynamic/h3_isaac_trials.py --out /mnt/.../h3 --layouts 4
    python evaluation/dynamic/h3_isaac_trials.py --out /mnt/.../h3 --report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SIM = Path("/home/ravindu/isaac_ws/src/isaac-go2-ros2")
SHARED = Path("/home/ravindu/dataset/navigation_plans")
C_SHARED = "/home/ubuntu/dataset/navigation_plans"
CONTAINER = "isaac-go2-ros2"
ROS = "source /opt/ros/humble/setup.bash; "
PY = sys.executable
MEMORY = "room0_yoloe_memory"
# (mover id, class asked for, group): unrecognised = the memory graph does not name it as that class
TARGETS = [("basket_75", "basket", "unrecognised"), ("pot_43", "pot", "unrecognised"),
           ("candle_79", "candle", "unrecognised"), ("vase_45", "vase", "recognised")]
UNCHANGED = [("chair_73", "chair", "unchanged")]
DISTRACTORS = ["book_12", "book_90"]          # moved too, never searched for
START = (0.76, 0.04, 0.0)                     # the Go2's spawn in room_0
COVIS = "sigma_k1=0.01 sigma_k2=0.002 hyp_vanish_min_frames=4"

ODOM_LOGGER = r'''
import json, math, os, sys, time
import rclpy
from nav_msgs.msg import Odometry
out = sys.argv[1]; stop = out + ".stop"
rclpy.init(); n = rclpy.create_node("h3_odom")
st = {"d": 0.0, "ref": None, "last": None}
def cb(m):
    p = m.pose.pose.position; st["last"] = (p.x, p.y)
    if st["ref"] is None: st["ref"] = (p.x, p.y); return
    step = math.hypot(p.x - st["ref"][0], p.y - st["ref"][1])
    if step >= 0.03: st["d"] += step; st["ref"] = (p.x, p.y)    # ignore standing jitter
n.create_subscription(Odometry, "/unitree_go2/odom", cb, 50)
t = time.time()
while not os.path.exists(stop):
    rclpy.spin_once(n, timeout_sec=0.2)
    if time.time() - t > 2: json.dump({"dist": st["d"], "last": st["last"]}, open(out, "w")); t = time.time()
json.dump({"dist": st["d"], "last": st["last"]}, open(out, "w"))
'''


def sh(cmd: str, log: Path, timeout: float | None = None, env: dict | None = None) -> int:
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}\n"); f.flush()
        try:
            return subprocess.run(["bash", "-lc", cmd], cwd=REPO, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                                  env={**os.environ, **(env or {})}).returncode
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n"); return 124


def docker(cmd: str, log: Path, timeout: float = 120, detach: bool = False) -> int:
    d = "-d " if detach else ""
    return sh(f"docker exec {d}{CONTAINER} bash -lc {json.dumps(ROS + cmd)}", log, timeout)


def mover(args: str, log: Path) -> str:
    r = subprocess.run(["bash", "-lc", f"cd {SIM} && timeout 120 ./sim_objects.sh {args}"], capture_output=True,
                       text=True)
    with open(log, "a") as f:
        f.write(f"\n$ sim_objects.sh {args}\n{r.stdout[-2000:]}{r.stderr[-500:]}")
    return r.stdout


def positions(log: Path) -> dict:
    out = mover("list --json", log)
    d = json.loads(out[out.index("{"):])
    return {o["id"]: (o["x"], o["y"]) for o in d["objects"]}


def restart_sim(log: Path) -> bool:
    """docker restart: the sim starts again in the same container (Nav2, installed by hand, stays), every object at
    home and the Go2 standing at its spawn point. The Go2 can wedge itself against furniture for good (room_0's
    couch: no command moved it), so every search starts from a fresh sim."""
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    sh(f"docker restart -t 20 {CONTAINER}", log, 180)
    for _ in range(72):
        time.sleep(5)
        if subprocess.run(["bash", "-lc", f"docker logs --since {since} {CONTAINER} 2>&1 | grep -a -q 'ObjectMover\\] [0-9]'"]
                          ).returncode == 0:
            time.sleep(15)
            return True
    return False


def reset_world(moved: dict, log: Path) -> None:
    """Fresh sim, then the layout's objects to their new spots again."""
    for _ in range(2):
        if restart_sim(log):
            break
    for o, v in moved.items():
        x, y, yaw = (list(v) + [0.0])[:3]
        mover(f"move --move {o}={x:.2f},{y:.2f},{yaw:.0f} --force", log)


def archive(mark: float, dest: Path) -> None:
    """Recording folders the sim wrote to SHARED (root disk, nearly full) since mark -> dest on the HDD. The sim
    writes them as root: copied on the host, removed inside the container."""
    import shutil
    dest.mkdir(parents=True, exist_ok=True)
    for d in SHARED.iterdir():
        if d.is_dir() and d.stat().st_mtime > mark:
            try:
                shutil.copytree(d, dest / d.name, dirs_exist_ok=True)
            except (OSError, shutil.Error):
                continue                                 # unreadable: leave it where it is
            subprocess.run(["docker", "exec", CONTAINER, "rm", "-rf", f"{C_SHARED}/{d.name}"], capture_output=True)


def place(objs: list[str], rng: random.Random, pos: dict, cells: list, log: Path) -> dict:
    """Each object to a random free floor spot the memory saw empty (memory_seen_floor.py; the mover checks room);
    {id: (x, y)} of the ones moved."""
    moved = {}
    for oid in objs:
        for _ in range(40):
            c = rng.choice(cells)
            x, y = c["x"] + rng.uniform(-0.08, 0.08), c["y"] + rng.uniform(-0.08, 0.08)
            if math.hypot(x - START[0], y - START[1]) < 1.2 or math.hypot(x - pos[oid][0], y - pos[oid][1]) < 1.0 \
                    or any(math.hypot(x - m[0], y - m[1]) < 0.6 for m in moved.values()):
                continue
            yaw = round(rng.uniform(-180, 180))
            out = mover(f"move --move {oid}={x:.2f},{y:.2f},{yaw}", log)
            if "->" in out and "nothing to move" not in out and "skip:" not in out:
                moved[oid] = (x, y, yaw); break
    return moved


def new_visit(L: Path, name: str, rounds: int, gpu: str, log: Path) -> Path | None:
    """Exploration from S as the new visit -> data/processed/<name> -> covis + hypotheses. Returns the graph."""
    upd = REPO / "outputs" / "scene_graphs" / f"{name}_upd.pkl"
    if upd.exists() and (upd.parent / f"{name}_upd_hypotheses.json").exists():
        return upd
    mark = time.time()
    rc = sh(f"{PY} scripts/sim_explore.py --nav2 --max_rounds {rounds} --keep_depth --out_dir {L}/explore", log, 3600)
    recs = sorted(p for p in SHARED.glob("explore_*_[0-9][0-9]") if p.stat().st_mtime > mark and (p / "frames.csv").exists())
    if not recs:
        sh(f"echo 'exploration exit {rc}, no recordings'", log); return None
    raw = L / "raw"
    sh(f"{PY} -c 'import sys; from pathlib import Path; from scripts.explore_to_dataset import build_dataset; "
       f"print(build_dataset([Path(p) for p in sys.argv[1:]], Path(\"{raw}\"), min_move=0.05, min_turn=5.0, "
       f"source=\"h3 new visit\"))' {' '.join(map(str, recs))}", log, 600)
    archive(mark, L / "shared")                          # copied into raw: off the root disk
    proc = REPO / "data" / "processed" / f"{name}_new"
    (L / "processed").mkdir(exist_ok=True)
    if not proc.exists():
        proc.symlink_to(L / "processed")                 # point maps on the HDD, not the full root disk
    env = {"CUDA_VISIBLE_DEVICES": gpu, "PYTHONPATH": f"{REPO}:/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation"}
    if sh(f"{PY} scripts/run_static_scene_graph.py --config configs/pipeline.yaml --source {raw} --scene_name {name}_new "
          f"--pose_only --depth_backend reference --pose_backend reference", log, 3600, env):
        return None
    if sh(f"{PY} dynamic_updates/covis_gate/run_covis_update.py --config configs/pipeline.yaml --memory {MEMORY} "
          f"--dataset_dir data/processed/{name}_new --scene_name {name}_upd --set hypotheses=true {COVIS}", log, 5400, env):
        return None
    return upd if upd.exists() else None


def search(L: Path, upd: Path, grid: Path | None, cls: str, hyp: bool, n_places: int, gpu: str, log: Path,
           timeout: float) -> dict:
    (SHARED / "h3_odom.py").write_text(ODOM_LOGGER)
    odom = f"{C_SHARED}/h3_odom_{os.getpid()}.json"
    (SHARED / f"h3_odom_{os.getpid()}.json.stop").unlink(missing_ok=True)
    docker(f"/usr/bin/python3 {C_SHARED}/h3_odom.py {odom}", log, detach=True)
    slog = L / f"search_{cls}_{'hyp' if hyp else 'named'}.log"
    t0 = mark = time.time()
    rc = sh(f"bash scripts/sim_go_to.sh {json.dumps('find the ' + cls)} {MEMORY} --scene_graph {upd} --search {n_places} "
            f"--nav2 --target {cls} > {slog} 2>&1", log, timeout,
            {"TASK_LLM": "ollama", "TASK_HYPOTHESES": "1" if hyp else "0", "SEARCH_FRESH": "1",
             "CUDA_VISIBLE_DEVICES": gpu, **({"NAV2_GRID": str(grid)} if grid else {})})
    (SHARED / f"h3_odom_{os.getpid()}.json.stop").touch()
    time.sleep(4)
    try:
        dist = json.loads((SHARED / f"h3_odom_{os.getpid()}.json").read_text())["dist"]
    except Exception:  # noqa: BLE001
        dist = None
    text = slog.read_text(errors="replace") if slog.exists() else ""
    found_xyz, places = None, text.count("######## place ")
    for line in text.splitlines():
        if line.startswith("FOUND") and " at map " in line:
            try:
                found_xyz = [float(v) for v in line.split(" at map ")[1].split(";")[0].split()[:3]]
            except ValueError:
                found_xyz = []
    planned = [l.split("Target    : ")[1].strip() for l in text.splitlines() if l.startswith("Target    : ")]
    (REPO / "outputs" / "scene_graphs" / f"{MEMORY}_latest.pkl").unlink(missing_ok=True)
    archive(mark, L / "shared")
    return {"rc": rc, "found_xyz": found_xyz, "places": places, "dist_m": dist, "time_s": round(time.time() - t0),
            "planned": planned, "log": str(slog)}


def run_layouts(args) -> None:
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = {(r["layout"], r["target"], r["cond"]) for r in map(json.loads, res_path.read_text().splitlines())} \
        if res_path.exists() else set()
    mem_sg = REPO / "outputs" / "scene_graphs" / f"{MEMORY}.pkl"
    for k in range(args.layouts):
        name = f"h3L{k}"
        L = out / name; L.mkdir(exist_ok=True)
        log = L / "driver.log"
        todo = [(t, c) for t in TARGETS + UNCHANGED for c in (False, True) if (k, t[0], "hyp" if c else "named") not in done]
        if not todo:
            continue
        if args.max_searches:
            todo = todo[:args.max_searches]
        lay_path = L / "layout.json"
        if not lay_path.exists():
            rng = random.Random(1000 + k)
            restart_sim(log)                             # everything home, the Go2 at its spawn (START)
            pos = positions(log)
            cells = [c for c in json.loads(args.seen_floor.read_text())["cells"] if c["frames"] >= 3]
            moved = place([t[0] for t in TARGETS] + DISTRACTORS, rng, pos, cells, log)
            truth = positions(log)
            lay_path.write_text(json.dumps({"moved": moved, "truth": truth}, indent=1))
        lay = json.loads(lay_path.read_text())
        if not (REPO / "outputs" / "scene_graphs" / f"{name}_upd_hypotheses.json").exists():
            reset_world(lay["moved"], log)               # the new visit starts from the spawn too
        upd = new_visit(L, name, args.rounds, args.gpu, log)
        if upd is None:
            print(f"[{name}] new visit / covis failed: {log}", flush=True); continue
        grids = sorted((L / "explore").glob("**/grid.npz"))
        grid = grids[-1] if grids else None
        for (oid, cls, group), hyp in todo:
            for attempt in range(2):
                reset_world(lay["moved"], log)
                r = search(L, upd, grid, cls, hyp, args.places, args.gpu, log, args.search_timeout)
                if r["rc"] in (5, 6) and attempt == 0:   # fell over / grey camera: once more from a fresh sim
                    continue
                break
            tx, ty = lay["truth"][oid]
            ok = bool(r["found_xyz"]) and math.hypot(r["found_xyz"][0] - tx, r["found_xyz"][1] - ty) <= args.success_m
            row = {"layout": k, "target": oid, "class": cls, "group": group, "cond": "hyp" if hyp else "named",
                   "moved": oid in lay["moved"], "truth_xy": [tx, ty], "success": ok, **r}
            with res_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[{name}] {cls:7s} {row['cond']:5s} success={ok} places={r['places']} dist={r['dist_m']} rc={r['rc']}",
                  flush=True)


def mcnemar(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def report(args) -> None:
    rows = [json.loads(l) for l in (args.out / "results.jsonl").read_text().splitlines()]
    by = {(r["layout"], r["target"], r["cond"]): r for r in rows}
    lines = [f"# H3 in Isaac Sim: object search with and without change hypotheses (Replica room_0)", "",
             "| group | pairs | success, named only | success, + hypotheses | discordant (named / hyp) | McNemar p | "
             "median path named | median path + hyp |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ("unrecognised", "recognised", "unchanged"):
        pairs = [(by[(l, t, "named")], by[(l, t, "hyp")]) for (l, t, c) in by if c == "named" and
                 (l, t, "hyp") in by and by[(l, t, c)]["group"] == g]
        if not pairs:
            continue
        sn, sh_ = sum(a["success"] for a, _ in pairs), sum(b["success"] for _, b in pairs)
        b_, c_ = sum(a["success"] and not b["success"] for a, b in pairs), sum(b["success"] and not a["success"] for a, b in pairs)
        med = lambda v: f"{sorted(v)[len(v) // 2]:.1f} m" if v else "-"
        lines.append(f"| {g} | {len(pairs)} | {sn}/{len(pairs)} | {sh_}/{len(pairs)} | {b_} / {c_} | {mcnemar(b_, c_):.3f} | "
                     f"{med([a['dist_m'] for a, _ in pairs if a['dist_m'] is not None])} | "
                     f"{med([b['dist_m'] for _, b in pairs if b['dist_m'] is not None])} |")
    un = [(by[(l, t, "named")], by[(l, t, "hyp")]) for (l, t, c) in by if c == "named" and (l, t, "hyp") in by
          and by[(l, t, c)]["group"] == "unchanged" and by[(l, t, c)]["dist_m"] and by[(l, t, "hyp")]["dist_m"]]
    if un:
        ratio = sum(b["dist_m"] for _, b in un) / max(sum(a["dist_m"] for a, _ in un), 1e-6)
        lines += ["", f"Unchanged targets: path with hypotheses / path named only = {ratio:.2f} (H3 allows at most 1.3)."]
    lines += ["", "| layout | target | cond | success | places | path m | time s | planned places |",
              "|---:|---|---|---|---:|---:|---:|---|"]
    lines += [f"| {r['layout']} | {r['class']} | {r['cond']} | {r['success']} | {r['places']} | "
              f"{r['dist_m'] if r['dist_m'] is None else round(r['dist_m'], 1)} | {r['time_s']} | {', '.join(r['planned'])} |"
              for r in rows]
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layouts", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=8, help="exploration rounds of the new visit")
    ap.add_argument("--seen_floor", type=Path, help="memory_seen_floor.py output: where targets may go")
    ap.add_argument("--places", type=int, default=5, help="places a search may try")
    ap.add_argument("--success_m", type=float, default=1.0)
    ap.add_argument("--search_timeout", type=float, default=1800.0, help="seconds one search may take")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--max_searches", type=int, default=0, help="smoke test: at most this many searches per layout")
    args = ap.parse_args()
    report(args) if args.report else run_layouts(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

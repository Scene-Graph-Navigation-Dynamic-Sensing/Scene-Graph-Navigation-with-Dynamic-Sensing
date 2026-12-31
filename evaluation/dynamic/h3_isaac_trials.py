#!/usr/bin/env python3
"""H3 / E3 of docs/research_plan_unrecognised_changes.md in Isaac Sim (Replica room_0, Go2 + ZED):
do the recognition-free change hypotheses help the robot find an object that moved without being recognised?

Per layout (seeded):
  1. a fresh sim (docker restart): every object home, the Go2 at its spawn S
  2. the targets are moved to random free floor spots (cfg/sim.yaml object_mover; the robot at S keeps them away)
  3. the new visit: a short Nav2 exploration from S (sim_explore.py --max_rounds, depth kept)
  4. its recordings -> data/raw -> run_static_scene_graph --pose_only (sim depth and poses) -> covis against the
     memory with hypotheses (run_covis_update.py --set hypotheses=true + --covis settings)
  5. for every target and condition (--conds), each from a fresh sim with the layout placed again (the Go2 at S): scripts/sim_go_to.sh "find the <class>"
     --search N --nav2 --target <class> on the updated graph; TASK_LLM=ollama, TASK_HYPOTHESES 0 or 1
Success (judge()): the search reports FOUND within --success_m of the target's true position (from the mover), and no
other movable object is nearer to that spot. Searches lost to the sim (grey camera, a fall) are not recorded, so a
rerun does them again. Path: metres walked by the Go2's odometry during the search. Results: <out>/results.jsonl (one line per search; a rerun skips
what is there), report with tests: --report (--rejudge scores the stored finds again with the current rule).
Conditions: named = no hypotheses; hyp = appeared regions as places, searched before guessed furniture;
hyp_llm = the same places in the order the LLM picks them (ablation); b3 = detection-only belief search
(task_planning/belief_search.py, after CMAR-search).

    python evaluation/dynamic/h3_isaac_trials.py --out /mnt/.../h3 --layouts 4
    python evaluation/dynamic/h3_isaac_trials.py --out /mnt/.../h3 --report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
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
# (mover id, name asked for, group, the ids that count as found): unrecognised = the memory graph does not name it as
# that class. Named as a person would, by looks: Replica labels the jar "pot" and the bird figurine "candle". The
# request must fit nothing else in the room: both stools move and either counts; room_0 has three vases, so none is asked for.
TARGETS = [("basket_75", "basket", "unrecognised", ("basket_75",)), ("pot_43", "ceramic jar", "unrecognised", ("pot_43",)),
           ("candle_79", "bird figurine", "unrecognised", ("candle_79",)),
           ("stool_39", "stool", "recognised", ("stool_39", "stool_41"))]
UNCHANGED = [("chair_73", "chair", "unchanged", ("chair_73", "chair_74"))]
DISTRACTORS = ["stool_41", "vase_45", "book_12", "book_90"]          # moved too, never searched for
CONDS = {"named": {"TASK_HYPOTHESES": "0"}, "hyp": {"TASK_HYPOTHESES": "1", "TASK_HYP_FIRST": "1"},
         "b3": {"TASK_HYPOTHESES": "0", "TASK_BELIEF": "1"}, "hyp_llm": {"TASK_HYPOTHESES": "1", "TASK_HYP_FIRST": "0"}}
LOST = (5, 6)                                 # sim_go_to.sh: the Go2 fell over / the camera renders grey
CRASHED = (1, 2, 126, 127)                    # a script error (15 such runs were recorded as failures on 2026-12-23)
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


def judge(found, truth: dict, accept, success_m: float, clear_m: float = 0.15) -> bool:
    """found (x, y, ...) is the target: within success_m of an accepted object, with no other movable object
    nearer by clear_m or more (a book beside a chair is not the find: chair centres are ~0.4 m from where it is seen).
    Distance alone passed a "vase" on the plant stand, 0.90 m from the vase and 0.03 m from the stand (layout 1)."""
    if not found:
        return False
    d = {o: math.hypot(found[0] - p[0], found[1] - p[1]) for o, p in truth.items()}
    mine = min((d[o] for o in accept if o in d), default=math.inf)
    other = min((v for o, v in d.items() if o not in set(accept)), default=math.inf)
    return mine <= success_m and mine < other + clear_m


def look_places(shared: Path, new: set[str]) -> list[list[float]]:
    """Where the robot stood at each look-around of a search, in order (sim frame)."""
    import csv
    out = []
    for n in sorted(n for n in new if n.startswith("search_")):
        f = shared / n / "frames.csv"
        rows = list(csv.DictReader(f.open())) if f.exists() else []
        if rows:
            out.append([round(float(rows[0]["x"]), 3), round(float(rows[0]["y"]), 3)])
    return out


def first_look(looks: list, truth: dict, accept, reach_m: float) -> int | None:
    """The 1-based look-around first made within reach_m of the target, or None. Separate from success: the detector
    names the unrecognised targets in almost no frame (eval_verifier.py), so a search can go to the right place and
    still not report it."""
    for i, (x, y) in enumerate(looks or [], 1):
        if any(math.hypot(x - truth[o][0], y - truth[o][1]) <= reach_m for o in accept if o in truth):
            return i
    return None


def free_gb(p: Path) -> float:
    import shutil
    return shutil.disk_usage(p).free / 1e9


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


def sim_ready(logs: str, since: str) -> bool:
    """The object mover reported its objects after `since` (UTC, to the second). `docker logs --since` itself returned
    nothing on 2026-12-23 while the log was fine, so the stamps of `docker logs -t` are compared here."""
    return any(line[:19] >= since for line in logs.split("\n") if re.search(r"\[ObjectMover\] (\d+ movable|  \S)", line))


def restart_sim(log: Path) -> bool:
    """docker restart: the sim starts again in the same container (Nav2, installed by hand, stays), every object at
    home and the Go2 standing at its spawn point. The Go2 can wedge itself against furniture for good (room_0's
    couch: no command moved it), so every search starts from a fresh sim."""
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    sh(f"docker restart -t 20 {CONTAINER}", log, 180)
    for _ in range(72):
        time.sleep(5)
        out = subprocess.run(["docker", "logs", "-t", "--tail", "20000", CONTAINER], capture_output=True).stdout
        if sim_ready(out.decode(errors="replace"), since):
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


def thin(folder: str, names: list[str], every: int = 20) -> set[str]:
    """shutil.copytree ignore: of a search's look-around (~800 frames, 0.3 GB) every 20th frame is kept; its verify.json
    has the scores of the frames that were checked. The new visit's recordings are kept whole."""
    p = Path(folder)
    if p.name != "frames" or not p.parent.name.startswith("search_"):
        return set()
    return {n for n in names if n.endswith(".jpg") and n[:-4].isdigit() and int(n[:-4]) % every}


def archive(mark: float, dest: Path) -> None:
    """Recording folders the sim wrote to SHARED (root disk, nearly full) since mark -> dest on the HDD. The sim
    writes them as root: copied on the host, removed inside the container."""
    import shutil
    dest.mkdir(parents=True, exist_ok=True)
    for d in SHARED.iterdir():
        if d.is_dir() and d.stat().st_mtime > mark:
            try:
                shutil.copytree(d, dest / d.name, dirs_exist_ok=True, ignore=thin)
            except (OSError, shutil.Error):
                continue                                 # unreadable: leave it where it is
            subprocess.run(["docker", "exec", CONTAINER, "rm", "-rf", f"{C_SHARED}/{d.name}"], capture_output=True)


def place(objs: list[str], rng: random.Random, pos: dict, cells: list, log: Path) -> dict:
    """Each object to a random free floor spot the memory saw empty (memory_seen_floor.py; the mover checks room);
    {id: (x, y)} of the ones moved. A spot without room is swapped for the mover's nearest one that has it, when the
    memory saw that one empty too (a stool fits in few places: 24 random spots in a row were refused). Stools go first."""
    moved = {}

    def allowed(oid, x, y):
        return (math.hypot(x - START[0], y - START[1]) >= 1.2 and math.hypot(x - pos[oid][0], y - pos[oid][1]) >= 1.0
                and all(math.hypot(x - m[0], y - m[1]) >= 0.6 for m in moved.values())
                and any(math.hypot(x - c["x"], y - c["y"]) <= 0.15 for c in cells))

    def move(oid, x, y, yaw):
        out = mover(f"move --move {oid}={x:.2f},{y:.2f},{yaw:.0f}", log)
        return "->" in out and "nothing to move" not in out and "skip:" not in out, out
    for oid in sorted(objs, key=lambda o: not o.startswith("stool")):
        for _ in range(40):
            c = rng.choice(cells)
            x, y = c["x"] + rng.uniform(-0.08, 0.08), c["y"] + rng.uniform(-0.08, 0.08)
            if not allowed(oid, x, y):
                continue
            yaw = round(rng.uniform(-180, 180))
            ok, out = move(oid, x, y, yaw)
            if not ok and (m := re.search(rf"nearest point with room: --move {oid}=([-\d.]+),([-\d.]+),([-\d.]+)", out)):
                x, y, yaw = (float(v) for v in m.groups())
                ok = allowed(oid, x, y) and move(oid, x, y, yaw)[0]
            if ok:
                moved[oid] = (x, y, yaw); break
    return moved


def explore(L: Path, moved: dict, rounds: int, min_frames: int, log: Path) -> Path | None:
    """The new visit's recording as L/raw. Layouts 2 and 3 were lost to a grey camera and layout 0 kept 12 frames
    (2026-12-17), too few to show a change: up to three tries, each from a fresh sim."""
    import shutil
    raw = L / "raw"
    kept = lambda: len(list((raw / "depth").glob("*"))) if (raw / "depth").is_dir() else 0
    if kept() >= min_frames:
        return raw
    for attempt in range(3):
        shutil.rmtree(raw, ignore_errors=True)
        reset_world(moved, log)
        mark = time.time()
        rc = sh(f"{PY} scripts/sim_explore.py --nav2 --max_rounds {rounds} --keep_depth --out_dir {L}/explore", log, 3600)
        if "Traceback (most recent call last)" in log.read_text(errors="replace").rpartition("$ " + PY + " scripts/sim_explore.py")[2]:
            sys.exit(f"[{L.name}] the exploration crashed (exit {rc}): {log}")
        recs = sorted(p for p in SHARED.glob("explore_*_[0-9][0-9]") if p.stat().st_mtime > mark and (p / "frames.csv").exists())
        if recs:
            sh(f"{PY} -c 'import sys; from pathlib import Path; from scripts.explore_to_dataset import build_dataset; "
               f"print(build_dataset([Path(p) for p in sys.argv[1:]], Path(\"{raw}\"), min_move=0.05, min_turn=5.0, "
               f"source=\"h3 new visit\"))' {' '.join(map(str, recs))}", log, 600)
        archive(mark, L / "shared")                      # copied into raw: off the root disk
        if kept() >= min_frames:
            return raw
        print(f"[{L.name}] exploration {attempt + 1}/3: exit {rc}, {kept()} frames (need {min_frames})", flush=True)
    return None


def new_visit(L: Path, name: str, moved: dict, rounds: int, min_frames: int, gpu: str, log: Path) -> Path | None:
    """Exploration from S as the new visit -> data/processed/<name> -> covis + hypotheses. Returns the graph."""
    upd = REPO / "outputs" / "scene_graphs" / f"{name}_upd.pkl"
    if upd.exists() and (upd.parent / f"{name}_upd_hypotheses.json").exists():
        return upd
    raw = explore(L, moved, rounds, min_frames, log)
    if raw is None:
        return None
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


def search(L: Path, upd: Path, grid: Path | None, cls: str, cond: str, n_places: int, gpu: str, log: Path,
           timeout: float, views: Path | None = None) -> dict:
    (SHARED / "h3_odom.py").write_text(ODOM_LOGGER)
    odom = f"{C_SHARED}/h3_odom_{os.getpid()}.json"
    (SHARED / f"h3_odom_{os.getpid()}.json.stop").unlink(missing_ok=True)
    docker(f"/usr/bin/python3 {C_SHARED}/h3_odom.py {odom}", log, detach=True)
    slog = L / f"search_{cls.replace(' ', '_')}_{cond}.log"
    t0 = mark = time.time()
    rc = sh(f"bash scripts/sim_go_to.sh {json.dumps('find the ' + cls)} {MEMORY} --scene_graph {upd} --search {n_places} "
            f"--nav2 --target {json.dumps(cls)} > {slog} 2>&1", log, timeout,
            {"TASK_LLM": "ollama", **CONDS[cond], "SEARCH_FRESH": "1",
             "CUDA_VISIBLE_DEVICES": gpu, **({"NAV2_GRID": str(grid)} if grid else {}),
             **({"SEARCH_REGION_VIEWS": str(views)} if views and cond.startswith("hyp") else {})})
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
    shared = L / "shared"
    before = {d.name for d in shared.iterdir()} if shared.exists() else set()
    archive(mark, shared)
    return {"looks_xy": look_places(shared, {d.name for d in shared.iterdir()} - before), "rc": rc, "found_xyz": found_xyz, "places": places, "dist_m": dist, "time_s": round(time.time() - t0),
            "planned": planned, "log": str(slog), "best_guess": " as a best guess at " in text}


def check_disk(out: Path) -> None:
    """A search writes ~0.05 GB to the HDD (thin()) and passes its recordings through the root disk; both were full on
    2026-12-22."""
    for p, need in ((out, 0.6), (SHARED, 3.0)):
        if free_gb(p) < need:
            sys.exit(f"only {free_gb(p):.1f} GB free at {p} (need {need:.1f}): free some space, then rerun")


def rejudge(rows: list, args) -> list:
    """The stored finds scored with the current rule (the rows on disk stay as they are)."""
    accept = {t[0]: t[3] for t in TARGETS + UNCHANGED}
    kept = []
    for r in rows:
        if r["rc"] in LOST:
            continue
        lay = json.loads((Path(r["log"]).parent / "layout.json").read_text())
        kept.append({**r, "success": judge(r["found_xyz"], lay["truth"], accept.get(r["target"], (r["target"],)), args.success_m)})
    return kept


def run_layouts(args) -> None:
    for need in ("ros2/scene_graph_nav/config/nav2_go2.yaml", "scripts/sim_explore.py", "scripts/sim_go_to.sh"):
        if not (REPO / need).exists():                   # a partial copy of the repository on the server
            sys.exit(f"{REPO / need} is missing")
    check_disk(args.out.parent if not args.out.exists() else args.out)
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = {(r["layout"], r["target"], r["cond"]) for r in map(json.loads, res_path.read_text().splitlines())} \
        if res_path.exists() else set()
    mem_sg = REPO / "outputs" / "scene_graphs" / f"{MEMORY}.pkl"
    for k in range(args.first_layout, args.first_layout + args.layouts):
        name = f"{args.tag}L{k}"
        L = out / name; L.mkdir(exist_ok=True)
        log = L / "driver.log"
        todo = [(t, c) for t in TARGETS + UNCHANGED for c in args.conds if (k, t[0], c) not in done]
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
        if missing := [t[0] for t in TARGETS if t[0] not in lay["moved"]]:
            print(f"[{name}] no room found for {missing}: their searches are left out", flush=True)
            todo = [(t, c) for t, c in todo if t[0] not in missing]
        upd = new_visit(L, name, lay["moved"], args.rounds, args.min_frames, args.gpu, log)
        if upd is None:
            print(f"[{name}] new visit / covis failed: {log}", flush=True); continue
        grids = sorted((L / "explore").glob("**/grid.npz"))
        grid = grids[-1] if grids else None
        for (oid, cls, group, accept), cond in todo:
            check_disk(args.out)
            for _ in range(3):                           # lost to the sim: again from a fresh one
                reset_world(lay["moved"], log)
                r = search(L, upd, grid, cls, cond, args.places, args.gpu, log, args.search_timeout,
                           REPO / "data" / "processed" / f"{name}_new" if args.region_pictures else None)
                if r["rc"] not in LOST:
                    break
            else:
                print(f"[{name}] {cls} {cond}: lost to the sim three times (exit {r['rc']}), not recorded", flush=True)
                continue
            if r["rc"] in CRASHED:                       # a broken set-up, not a search that failed
                sys.exit(f"[{name}] {cls} {cond}: the search crashed (exit {r['rc']}), nothing recorded: {r['log']}")
            tx, ty = lay["truth"][oid]
            ok = judge(r["found_xyz"], lay["truth"], accept, args.success_m)
            row = {"layout": k, "target": oid, "class": cls, "group": group, "cond": cond,
                   "moved": oid in lay["moved"], "truth_xy": [tx, ty], "success": ok,
                   "first_look": first_look(r["looks_xy"], lay["truth"], accept, args.reach_m), **r}
            with res_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[{name}] {cls:7s} {row['cond']:5s} success={ok} places={r['places']} dist={r['dist_m']} rc={r['rc']}",
                  flush=True)


def mcnemar(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def report(args) -> None:
    rows = [json.loads(l) for l in (args.out / "results.jsonl").read_text().splitlines()]
    if args.rejudge:
        rows = rejudge(rows, args)
    by = {(r["layout"], r["target"], r["cond"]): r for r in rows}
    lines = ["# H3 in Isaac Sim: object search with and without change hypotheses (Replica room_0)", "",
             f"Reached: a look-around within {args.reach_m} m of the target, whether or not it was reported.", "",
             "| A vs B | group | pairs | success A | success B | discordant (A / B) | McNemar p | reached A | reached B | "
             "median path A | median path B |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    med = lambda v: f"{sorted(v)[len(v) // 2]:.1f} m" if v else "-"
    for ca, cb_ in (("named", "hyp"), ("b3", "hyp"), ("hyp_llm", "hyp"), ("named", "b3")):
        for g in ("unrecognised", "recognised", "unchanged"):
            pairs = [(by[(l, t, ca)], by[(l, t, cb_)]) for (l, t, c) in by if c == ca and
                     (l, t, cb_) in by and by[(l, t, c)]["group"] == g]
            if not pairs:
                continue
            n, A, B = len(pairs), [x for x, _ in pairs], [x for _, x in pairs]
            b_ = sum(x["success"] and not y["success"] for x, y in pairs)
            c_ = sum(y["success"] and not x["success"] for x, y in pairs)
            got = lambda rs: f"{sum(r.get('first_look') is not None for r in rs)}/{n}" if all("looks_xy" in r for r in rs) else "-"
            lines.append(f"| {ca} vs {cb_} | {g} | {n} | {sum(r['success'] for r in A)}/{n} | {sum(r['success'] for r in B)}/{n} | "
                         f"{b_} / {c_} | {mcnemar(b_, c_):.3f} | {got(A)} | {got(B)} | "
                         f"{med([r['dist_m'] for r in A if r['dist_m'] is not None])} | "
                         f"{med([r['dist_m'] for r in B if r['dist_m'] is not None])} |")
    un = [(by[(l, t, "named")], by[(l, t, "hyp")]) for (l, t, c) in by if c == "named" and (l, t, "hyp") in by
          and by[(l, t, c)]["group"] == "unchanged" and by[(l, t, c)]["dist_m"] and by[(l, t, "hyp")]["dist_m"]]
    if un:
        ratio = sum(b["dist_m"] for _, b in un) / max(sum(a["dist_m"] for a, _ in un), 1e-6)
        lines += ["", f"Unchanged targets: path with hypotheses / path named only = {ratio:.2f} (H3 allows at most 1.3)."]
    lines += ["", "| layout | target | cond | success | first look at it | places | path m | time s | planned places |",
              "|---:|---|---|---|---:|---:|---:|---:|---|"]
    lines += [f"| {r['layout']} | {r['class']} | {r['cond']} | {r['success']} | {r.get('first_look') or '-'} | {r['places']} | "
              f"{r['dist_m'] if r['dist_m'] is None else round(r['dist_m'], 1)} | {r['time_s']} | {', '.join(r['planned'])} |"
              for r in rows]
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layouts", type=int, default=4)
    ap.add_argument("--first_layout", type=int, default=0, help="start at this layout number (its seed is 1000 + number)")
    ap.add_argument("--rounds", type=int, default=8, help="exploration rounds of the new visit")
    ap.add_argument("--seen_floor", type=Path, help="memory_seen_floor.py output: where targets may go")
    ap.add_argument("--places", type=int, default=5, help="places a search may try")
    ap.add_argument("--success_m", type=float, default=0.6)
    ap.add_argument("--reach_m", type=float, default=1.5, help="a look-around this close to the target reached it")
    ap.add_argument("--search_timeout", type=float, default=1800.0, help="seconds one search may take")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--rejudge", action="store_true", help="with --report: score the stored finds again")
    ap.add_argument("--conds", nargs="+", default=["named", "hyp"], choices=sorted(CONDS))
    ap.add_argument("--region_pictures", action="store_true", help="hyp conditions: order the regions by their pictures")
    ap.add_argument("--tag", default="h3b", help="names the layouts' graphs; h3 is the 2026-12-17 run's")
    ap.add_argument("--min_frames", type=int, default=120, help="frames a new visit must keep (layout 1 kept ~200)")
    ap.add_argument("--max_searches", type=int, default=0, help="smoke test: at most this many searches per layout")
    args = ap.parse_args()
    report(args) if args.report else run_layouts(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Run an object-search test matrix in Isaac Sim and score each run against the sim's layout.

    python scripts/sim_search_batch.py configs/tests/room_0_search_matrix.yaml OUT_DIR [--only ID ...]

Runs on the lab server from the repo root, in the scene_graph conda env, with the sim container
isaac-go2-ros2 up. Each run (or each chain of runs) does these steps:
  1. Check that the root disk has >= 10 GB free, the HDD is mounted, the selected GPUs are free and no other
     search is running.
  2. Restart the sim until the camera renders colour (explore_tests/restart_until_colour.sh).
  3. Move the run's objects with ./sim_objects.sh move. The move log is the ground truth.
  4. Run scripts/sim_go_to.sh TASK SCENE --search N --nav2 --dynamic --target LABEL, with the env of
     explore_tests/run_rt_dyn.sh and a hard timeout.
  5. Parse the log for the exit code, the FOUND point and the step times. Check the robot's height
     and score the change detection (explore_tests/gt_layout.py + score_covis.py).
  6. Add one row to OUT_DIR/results.csv and results.md.

outputs/scene_graphs/<scene>_latest.pkl is copied aside before the first run and put back after
the last one, so the campaign leaves the memory as it found it.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

HDD = Path("/mnt/ravindu/rvk_HDD/Ravindu")
TESTS = HDD / "explore_tests"
SIM_DIR = Path.home() / "isaac_ws/src/isaac-go2-ros2"
MOVE_LOGS = SIM_DIR / "logs/object_moves"
NAV_PLANS = Path.home() / "dataset/navigation_plans"
CONTAINER = "isaac-go2-ros2"
MEMORY_LOG = MOVE_LOGS / "20261207_134159_16efb73f.json"   # its 'before' = the layout the memory saw
EXTERNAL = "/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation"

ENV = {
    "CUDA_VISIBLE_DEVICES": os.getenv("SIM_BATCH_SEARCH_GPU", "1"),
    "SEARCH_SERVER_GPU": os.getenv("SIM_BATCH_COVIS_GPU", "2"),
    "SEARCH_DETECT_GPU": os.getenv("SIM_BATCH_COVIS_GPU", "2"), "HF_HUB_OFFLINE": "1",
    "NAV2_GRID": str(TESTS / "pipe1/grid.npz"),
    "SGN_NO_CLIP": "1",                                    # YOLOE embeddings only: loading CLIP is an error
    "SEARCH_RAW_ROOT": str(HDD / "datasets/raw"),
}
FIELDS = ["id", "chain", "task", "target", "start", "outcome", "success", "exit", "found_by", "found_xy",
          "gt_xy", "error_m", "places", "total_s", "plan_s", "astar_s", "walk_s", "look_s", "update_s",
          "after_last_kf_s", "writeback_s", "writeback", "robot_z", "removed", "moved", "added", "covis_score",
          "covis_false_removed", "note"]


def log(msg):
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def sh(cmd, timeout=None, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, **kw)


# ---------------------------------------------------------------------------------------------- checks
def preflight():
    """None if the server is ready for a run, else the reason it is not."""
    # SIM_BATCH_MIN_ROOT_GB lowers the bar when the shared SSD is short: a room_0 run writes ~0.2 GB to root
    min_gb = float(os.environ.get("SIM_BATCH_MIN_ROOT_GB", "10"))
    free_gb = shutil.disk_usage("/").free / 2**30
    if free_gb < min_gb:
        return f"root disk {free_gb:.1f} GB free (< {min_gb:g})"
    if not (HDD / "worktrees").is_dir():
        return "HDD not mounted"
    if sh("docker ps --format '{{.Names}}'").stdout.split().count(CONTAINER) != 1:
        return "sim container not running"
    if sh("pgrep -f 'scripts/[s]im_go_to.sh'").stdout.strip():
        return "another sim_go_to.sh is running"
    return None


def gpus_busy():
    """Selected GPU memory (MiB) held by other jobs. Ollama (the planner's fallback) and the sim do not count."""
    idx = dict(l.split(", ")[::-1] for l in
               sh("nvidia-smi --query-gpu=index,uuid --format=csv,noheader").stdout.strip().splitlines())
    used = {}
    for l in sh("nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits").stdout.strip().splitlines():
        pid, uuid, mib = [x.strip() for x in l.split(",")]
        cmd = sh(f"ps -o cmd= -p {pid}").stdout
        if "ollama" in cmd or "isaac_go2_ros2" in cmd:
            continue
        g = int(idx.get(uuid, -1))
        used[g] = used.get(g, 0) + int(mib)
    selected = {int(ENV[key]) for key in ("CUDA_VISIBLE_DEVICES", "SEARCH_SERVER_GPU", "SEARCH_DETECT_GPU")}
    if os.getenv("SEARCH_EMBED_GPU"):
        selected.add(int(os.environ["SEARCH_EMBED_GPU"]))
    return {g: m for g, m in used.items() if g in selected and m > 1500}


def kill_leftovers(since_ts):
    """Kill what a finished run left behind: its change-detection server, verifier and their
    multiprocessing workers (a failed run once left two workers holding 4 GB of GPU 1)."""
    age = time.time() - since_ts
    killed = []
    # a worker becomes an orphan (ppid 1) only once its server is killed: pass again until none is left
    # (2026-12-09 M3_plant: one pass killed the server and left its worker holding 4 GB of GPU 1)
    for _ in range(3):
        n = len(killed)
        for l in sh("ps -u $(id -u) -o pid=,ppid=,etimes=,cmd=").stdout.splitlines():
            pid, ppid, et, cmd = l.split(None, 3)
            if int(et) > age or pid in killed:
                continue                                 # older than the run: not ours
            if any(k in cmd for k in ("covis_server.py", "search_memory.py", "verify_target.py")) or (
                    "multiprocessing.spawn" in cmd and ppid == "1"):
                try:
                    os.kill(int(pid), signal.SIGKILL); killed.append(pid)
                except ProcessLookupError:
                    pass
        if len(killed) == n and n:
            break
        time.sleep(2)
    if killed:
        log(f"killed leftovers {killed}")


def wait_ready(max_wait_s=7200):
    t0 = time.time()
    while True:
        why = preflight()
        if why and "disk" in why or why == "HDD not mounted":
            return why                                  # these do not fix themselves
        busy = gpus_busy()
        if not why and not busy:
            return None
        if time.time() - t0 > max_wait_s:
            return why or f"GPUs busy {busy}"
        log(f"waiting: {why or f'GPUs busy {busy}'}")
        time.sleep(60)


def robot_z():
    out = sh(f"docker exec {CONTAINER} bash -lc 'source /opt/ros/humble/setup.bash; timeout 20 "
             "/usr/bin/python3 /home/ubuntu/isaac-go2-ros2/waypoint_follower.py --print_pose 2>/dev/null' | tail -1",
             timeout=60).stdout.split()
    try:
        return float(out[2])
    except (IndexError, ValueError):
        return None


# ------------------------------------------------------------------------------------------- sim steps
def restart_sim():
    r = sh(f"bash {TESTS}/restart_until_colour.sh", timeout=1800)
    log(f"sim restart: {r.stdout.strip().splitlines()[-1:] or r.stderr[-200:]}")
    return r.returncode == 0


def moved_poses(move_log):
    """{object id: (x, y)} of the moves the sim made, from its move log."""
    if not move_log or not Path(move_log).is_file():
        return {}
    res = json.load(open(move_log)).get("result") or {}
    return {m["id"]: (m["x"], m["y"]) for m in res.get("moved", [])}


def move_objects(moves, run_dir):
    """Move the objects; returns (move log path or None, error text or None). Every requested move
    must be made: the mover skips a spot that is too near the robot or overlaps another object,
    prints "skip:" and still exits 0, and the 2026-12-09 campaign then ran 8 tasks with the target
    or a distractor left at home."""
    if not moves:
        return None, None
    before = set(os.listdir(MOVE_LOGS))
    args = " ".join(f"--move {k}={x},{y},0" for k, (x, y) in moves.items())
    r = sh(f"cd {SIM_DIR} && ./sim_objects.sh move {args}", timeout=300)
    (run_dir / "move.txt").write_text(r.stdout + r.stderr)
    new = sorted(set(os.listdir(MOVE_LOGS)) - before)
    if r.returncode != 0 or not new:
        return None, f"move failed (rc {r.returncode}): {(r.stdout + r.stderr)[-300:]}"
    done = {}
    for f in new:
        done |= moved_poses(MOVE_LOGS / f)
    missed = [k for k, xy in moves.items() if k not in done or math.dist(done[k], xy) > 0.05]
    if missed:
        skips = [ln.strip() for ln in r.stdout.splitlines() if ln.startswith(("skip:", "REJECTED", "    - "))]
        return MOVE_LOGS / new[-1], f"moves not made: {missed}; {' | '.join(skips)[:400]}"
    return MOVE_LOGS / new[-1], None


def stop_task():
    sh(f"bash {TESTS}/stop_task.sh", timeout=120)


def run_task(run, label, fresh, run_dir, timeout_s, places):
    """Run sim_go_to.sh; returns (exit code or 'timeout', log lines with timestamps, wall seconds)."""
    env = dict(os.environ, **ENV)
    env.pop("SEARCH_FRESH", None)
    if fresh:
        env["SEARCH_FRESH"] = "1"
    cmd = ["bash", "scripts/sim_go_to.sh", run["task"], SCENE, "--search", str(places), "--nav2", "--dynamic",
           "--target", label]
    log(f"run {run['id']}: {' '.join(cmd)}{' (fresh memory)' if fresh else ''}")
    lines, t0 = [], time.time()
    with open(run_dir / "run.log", "w") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                             start_new_session=True, bufsize=1)
        q = queue.Queue()
        threading.Thread(target=lambda: [q.put(l) for l in p.stdout] + [q.put(None)], daemon=True).start()
        rc = None
        while True:
            try:
                line = q.get(timeout=1)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                stamped = f"{datetime.now():%H:%M:%S.%f}"[:-3] + " " + line.rstrip("\n")
                fh.write(stamped + "\n"); fh.flush(); lines.append(stamped)
            elif time.time() - t0 > timeout_s:
                log(f"run {run['id']}: timeout after {timeout_s} s, stopping")
                stop_task()
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                rc = "timeout"
                break
        try:
            code = p.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); code = p.wait()
        rc = rc or code
        total = time.time() - t0
        fh.write(f"{datetime.now():%H:%M:%S.%f}"[:-3] + f" TOTAL {total:.1f} s (exit {rc})\n")
    return rc, lines, total


# ------------------------------------------------------------------------------------------------ parse
def _clock(line):
    h, m, s = line[:12].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_log(lines):
    out = {"places": 0, "plan_s": 0.0, "astar_s": 0.0, "walk_s": 0.0, "look_s": 0.0, "update_s": 0.0,
           "after_last_kf_s": [], "writeback_s": None, "found_by": "", "found_xy": None, "removed": "",
           "moved": "", "added": "", "fell": False, "writeback": "", "planning_failed": False}
    astar_t = look_t = found_t = upd_t = None
    for ln in lines:
        body = ln[13:]
        if m := re.search(r"Task planning took ([\d.]+) s", body):
            out["plan_s"] += float(m.group(1))
        if "== 3/4 A* path" in body:
            astar_t = _clock(ln)
        if astar_t is not None and "== 4/4 Nav2 goal" in body:
            out["astar_s"] += _clock(ln) - astar_t; astar_t = None
        if m := re.search(r"nav2 walk: exit \d+ in ([\d.]+) s", body):
            out["walk_s"] += float(m.group(1))
        if "== check: is the" in body:
            out["places"] += 1; look_t = _clock(ln)
        if look_t is not None and body.startswith(("FOUND", "NOT FOUND", "==")) and "== check" not in body:
            out["look_s"] += _clock(ln) - look_t; look_t = None
        if m := re.search(r"memory update: exit \d+ in ([\d.]+) s", body):
            out["update_s"] += float(m.group(1)); upd_t = _clock(ln)
        if body.startswith("{") and '"timing"' in body:
            try:
                d = json.loads(body)
                if (a := d["timing"].get("server", {}).get("after_last_keyframe_s")) is not None:
                    out["after_last_kf_s"].append(a)
            except (json.JSONDecodeError, KeyError):
                pass
        if m := re.search(r"memory now: removed (\[.*?\]) \| moved (\[.*?\]) \| added (\[.*?\])", body):
            out["removed"], out["moved"], out["added"] = m.groups()
        if m := re.match(r'FOUND "[^"]+" (from (.+?) \(place (\d+)\)|while exploring) at map ([-\d.]+) ([-\d.]+)', body):
            out["found_by"] = f"{m.group(2)}@place{m.group(3)}" if m.group(2) else "exploration"
            out["found_xy"] = (float(m.group(4)), float(m.group(5)))
            found_t = _clock(ln)
        if "task planning failed" in body:
            out["planning_failed"] = True
        if "memory not updated" in body:
            out["writeback"] = "not updated"
        elif body.startswith("memory from") and "saved" in body:
            out["writeback"] = "ok"
        if "has fallen" in body:
            out["fell"] = True
        if "memory from" in body and "saved" in body and (upd_t or found_t) is not None:
            out["writeback_s"] = round(_clock(ln) - (upd_t or found_t), 1)   # after the last update
    return out


def score_covis(start_ts, move_log, run_dir):
    """Score the run's last change-detection summary against the sim layout; returns (score, false removals)."""
    dyn = [d for d in NAV_PLANS.glob("dyn_*") if d.stat().st_mtime >= start_ts]
    summaries = []
    for d in dyn:
        for srv in d.glob("covis/server.log"):
            summaries += re.findall(r"'summary': '([^']+)'", srv.read_text(errors="ignore"))
    if not summaries or move_log is None:
        return "", ""
    gt = run_dir / "gt.jsonl"
    r = sh(f"python {TESTS}/gt_layout.py {MEMORY_LOG} {move_log} vase_45=-0.57,1.73")
    gt.write_text(r.stdout)
    env = dict(os.environ, PYTHONPATH=f"{os.getcwd()}:{EXTERNAL}")
    r = sh(f"python {TESTS}/score_covis.py {summaries[-1]} outputs/scene_graphs/{SCENE}.pkl {gt}", env=env, timeout=600)
    (run_dir / "covis_score.txt").write_text(r.stdout + r.stderr[-2000:])
    score = re.search(r"score (\d+/\d+)", r.stdout)
    false_rm = re.search(r"removed with no GT change: (\[.*?\])", r.stdout)
    return (score.group(1) if score else "error"), (false_rm.group(1) if false_rm else "")


def classify(run, M, rc, p, fell, layout):
    """(outcome, success, true xy, error m) of one run. The task is the search: a target found at its
    true place counts as found even when the memory write-back after it failed (that goes in the note)."""
    gt_xy, err_m = None, None
    if run["target"] and p["found_xy"]:
        cands = [tuple(layout.get(o, M["home"][o])) for o in M["targets"][run["target"]]]
        gt_xy = min(cands, key=lambda c: math.dist(c, p["found_xy"]))
        err_m = round(math.dist(gt_xy, p["found_xy"]), 2)
    if fell:
        outcome = "fell"
    elif rc == "timeout":
        outcome = "timeout"
    elif rc == 6:
        outcome = "grey_render"
    elif run["target"] is None:
        outcome = "clean_not_found" if rc == 4 else ("false_found" if p["found_xy"] else f"exit_{rc}")
    elif err_m is not None:
        outcome = "found" if err_m <= M["success_radius_m"] else "wrong_place"
    elif rc == 1 and p["planning_failed"]:
        outcome = "planning_failed"
    elif p["found_by"]:
        outcome = "found_no_xy"
    elif rc == 4:
        outcome = "not_found"
    else:
        outcome = f"exit_{rc}"
    success = outcome in ("found", "clean_not_found") or (run["target"] is None and outcome == "timeout")
    return outcome, success, gt_xy, err_m


def rescore(M, out):
    """Rebuild results.csv / results.md from each run's run.log (keeps the rows' robot z and covis score)."""
    old = {}
    for r in csv.DictReader(open(out / "results.csv")):
        old[r["id"]] = r                                     # the last row of a run id wins
    runs = {r["id"]: r for r in M["runs"]}
    rows, chain_layout = [], {}
    for rid, o in old.items():
        log_path, lay = out / rid / "run.log", out / rid / "layout.json"
        if rid not in runs or not log_path.exists():
            rows.append(o | {"success": o["success"] == "True"}); continue
        lines = log_path.read_text(errors="ignore").splitlines()
        m = re.search(r"TOTAL ([\d.]+) s \(exit (\S+)\)", lines[-1]) if lines else None
        rc = m.group(2) if m else "?"
        rc = int(rc) if rc.lstrip("-").isdigit() else rc
        p = parse_log(lines)
        # the layout the sim made (older layout.json files hold the asked moves, some never made)
        move_log = json.loads(lay.read_text()).get("move_log") if lay.exists() else None
        made = moved_poses(move_log) if move_log not in (None, "None") else {}
        chain = runs[rid].get("chain")
        chain_layout = (chain_layout if chain and runs[rid].get("moves") is None else {}) | made
        layout = dict(chain_layout)
        missed = [k for k in (runs[rid].get("moves") or {}) if k not in made]
        if missed:
            o["note"] = f"moves not made: {missed}"
        z = float(o["robot_z"]) if o.get("robot_z") not in ("", None, "None") else None
        fell = p["fell"] or rc == 5 or (z is not None and z < 0.25)
        outcome, success, gt_xy, err_m = classify(runs[rid], M, rc, p, fell, layout)
        o |= {"outcome": outcome, "success": success, "exit": rc, "found_by": p["found_by"],
              "found_xy": p["found_xy"] and f"{p['found_xy'][0]:.2f},{p['found_xy'][1]:.2f}",
              "gt_xy": gt_xy and f"{gt_xy[0]:.2f},{gt_xy[1]:.2f}", "error_m": err_m,
              "writeback": p["writeback"]}
        rows.append(o)
    with open(out / "results_rescored.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    write_md(rows, out / "results_rescored.md")
    log(f"rescored {len(rows)} runs -> {out / 'results_rescored.md'}")


# ------------------------------------------------------------------------------------------------- main
def write_md(rows, path):
    cols = ["id", "outcome", "error_m", "found_by", "places", "total_s", "look_s", "update_s", "after_last_kf_s",
            "writeback", "robot_z", "covis_score", "note"]
    with open(path, "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n")
        n = [r for r in rows if r["target"] != "absent"]
        ok = sum(r["success"] for r in n)
        f.write(f"\n{ok}/{len(n)} target runs succeeded; absent-target runs clean: "
                f"{sum(r['success'] for r in rows if r['target'] == 'absent')}/"
                f"{sum(r['target'] == 'absent' for r in rows)}\n")


def main():
    global SCENE
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))      # so `kill` still restores the memory
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matrix")
    ap.add_argument("--config", type=Path, help="override pipeline config for both search and the change server")
    ap.add_argument("out")
    ap.add_argument("--only", nargs="*", help="run ids to run (default: all)")
    ap.add_argument("--rescore", action="store_true", help="only rebuild the results from the run logs")
    a = ap.parse_args()

    M = yaml.safe_load(open(a.matrix))
    SCENE = M["scene"]
    config = a.config.resolve(strict=True) if a.config else TESTS / f"{SCENE}.yaml"
    ENV["SEARCH_CONFIG"] = ENV["SEARCH_SERVER_CONFIG"] = str(config)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.rescore:
        return rescore(M, out)
    runs = [r for r in M["runs"] if not a.only or r["id"] in a.only]

    latest = Path(f"outputs/scene_graphs/{SCENE}_latest.pkl")
    updates = Path(f"outputs/scene_graphs/{SCENE}_latest_updates.json")
    backup = {}
    for f in (latest, updates):
        if f.exists():
            backup[f] = out / f"backup_{f.name}"
            shutil.copy2(f, backup[f])
    if latest.exists():
        log(f"memory backup: {latest} sha256 {hashlib.sha256(latest.read_bytes()).hexdigest()[:16]}")

    csv_path, rows = out / "results.csv", []
    if csv_path.exists():
        rows = [r | {"success": r["success"] == "True"} for r in csv.DictReader(open(csv_path))]

    def record(row):
        rows.append(row)
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        write_md(rows, out / "results.md")
    chain_layout, prev_chain = {}, None
    try:
        for run in runs:
            chain = run.get("chain")
            first_in_chain = chain is None or chain != prev_chain
            prev_chain = chain
            run_dir = out / run["id"]; run_dir.mkdir(exist_ok=True)
            row = {k: "" for k in FIELDS} | {"id": run["id"], "chain": chain or "", "task": run["task"],
                                             "target": run["target"] or "absent",
                                             "start": f"{datetime.now():%F %T}", "success": False}
            label = run["target"] or run.get("label", run["task"].split()[-1])

            why = wait_ready()
            if why:
                row |= {"outcome": "infra", "note": f"not started: {why}"}
                log(f"run {run['id']}: {row['note']}; stopping the campaign")
                record(row); break
            move_log = None
            if first_in_chain:
                chain_layout = {}
                if not restart_sim():
                    row |= {"outcome": "infra", "note": "sim did not render colour after 4 restarts"}
                    record(row); continue
                if chain:                                  # a chain starts from the exploration memory
                    latest.unlink(missing_ok=True); updates.unlink(missing_ok=True)
            move_log, err = move_objects(run.get("moves") or {}, run_dir)
            if err:
                row |= {"outcome": "layout_not_made", "note": err}
                log(f"run {run['id']}: {err}; not run")
                record(row); prev_chain = None; continue
            chain_layout |= moved_poses(move_log)           # the poses the sim reports, not the asked ones
            (run_dir / "layout.json").write_text(json.dumps({"moves": chain_layout, "move_log": str(move_log)}))

            start_ts = time.time()
            for attempt in range(3):
                rc, lines, total = run_task(run, label, first_in_chain, run_dir, M["timeout_s"], M["search_places"])
                kill_leftovers(start_ts)
                p = parse_log(lines)
                if not (rc == 1 and p["planning_failed"] and p["walk_s"] == 0 and attempt < 2):
                    break
                shutil.copy(run_dir / "run.log", run_dir / f"run_planning_failed_{attempt}.log")
                row["note"] = f"planning failed {attempt + 1}x before the robot moved, retried"
                log(f"run {run['id']}: task planning failed before the robot moved; retry in 120 s")
                time.sleep(120)
                start_ts = time.time()
            z = robot_z()
            fell = p["fell"] or rc == 5 or (z is not None and z < 0.25)

            outcome, success, gt_xy, err_m = classify(run, M, rc, p, fell, chain_layout)
            cov, false_rm = score_covis(start_ts, move_log or (MOVE_LOGS / sorted(os.listdir(MOVE_LOGS))[-1]), run_dir)
            alk = p["after_last_kf_s"]
            row |= {"outcome": outcome, "success": success, "exit": rc, "found_by": p["found_by"],
                    "found_xy": p["found_xy"] and f"{p['found_xy'][0]:.2f},{p['found_xy'][1]:.2f}",
                    "gt_xy": gt_xy and f"{gt_xy[0]:.2f},{gt_xy[1]:.2f}", "error_m": err_m,
                    "places": p["places"], "total_s": round(total, 1), "plan_s": round(p["plan_s"], 1),
                    "astar_s": round(p["astar_s"], 1), "walk_s": round(p["walk_s"], 1),
                    "look_s": round(p["look_s"], 1), "update_s": round(p["update_s"], 1),
                    "after_last_kf_s": "/".join(f"{x:.1f}" for x in alk), "writeback_s": p["writeback_s"],
                    "robot_z": z, "removed": p["removed"], "moved": p["moved"], "added": p["added"],
                    "covis_score": cov, "covis_false_removed": false_rm, "writeback": p["writeback"]}
            log(f"run {run['id']}: {outcome} (exit {rc}, error {err_m} m, {total:.0f} s)")
            record(row)
            if fell:
                prev_chain = None                          # the next run restarts the sim
    finally:
        for f in (latest, updates):
            if f in backup:
                shutil.copy2(backup[f], f)
            else:
                f.unlink(missing_ok=True)
        if latest.exists():
            log(f"memory restored: sha256 {hashlib.sha256(latest.read_bytes()).hexdigest()[:16]}")
        write_md(rows, out / "results.md")


if __name__ == "__main__":
    main()

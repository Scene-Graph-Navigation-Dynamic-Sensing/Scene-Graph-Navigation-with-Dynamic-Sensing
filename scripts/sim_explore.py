#!/usr/bin/env python3
"""
sim_explore.py — Explore an unseen room in Isaac Sim with the Go2.
==================================================================
The first mapping run without a human driver. Runs on the host (conda env
scene_graph); the camera recorder and the waypoint follower run in the sim
container, as in scripts/sim_go_to.sh.

    python scripts/sim_explore.py [--max_rounds 40] [--no_quality] [--dataset]

1. Checks the camera is not rendering flat grey (exit 6).
2. Turns 360 deg in place, recording depth, and adds it to the grid.
3. Each round: plan_next() (navigation/exploration.py) gives the next
   viewpoint and the path there. The follower walks it and turns to the
   viewpoint's heading while the recorder records depth; the frames go into
   the grid. A viewpoint the Go2 cannot reach (follower stall) is skipped
   from then on, after backing up SEARCH_BACKUP_M.
4. Stops when no frontier and no quality target is left (exit 0), or after
   --max_rounds (exit 4). Exit 5: the Go2 fell over.

The plan is in the sim frame (no map exists yet), so the follower gets an
identity alignment. Every round writes round_NN.png (grid, targets, tour,
path) and log.json (pose, phase, gain, coverage, walked metres, timings) to
--out_dir; grid.npz holds the final grid.

--nav2 walks with Nav2 (ros2/scene_graph_nav go2_nav2.launch.py) instead of
the waypoint follower: footprint costmaps, live depth obstacles, velocity
smoother and recoveries. The exploration grid is Nav2's map: written as
map_NN.pgm/.yaml each round and loaded with map_server's load_map service.
Unknown cells stay unknown, and the global planner keeps to known free
space; Nav2's voxel layer adds what the camera sees. Turns are gentler than the repo
config (angular acceleration 1.0 rad/s2 instead of 3.0-3.2). Needs the
ros2/ packages built in NAV2_WS (default: the nav2_eval workspace).

--dataset also runs the sim repo's record_dataset.py for the whole run: the
RGB-D + IMU + odom recording that the offline mapping takes. It writes about
4 MB a frame to the container's ~/dataset (root disk): mind the space.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from navigation.exploration import (FREE, OCCUPIED, ExplorationGrid, ExploreParams, coverage, frame_to_grid,  # noqa: E402
                                    frontier_mask, plan_next)
from scripts.explore_replay import draw, load_recording  # noqa: E402

CONTAINER = os.environ.get("ISAAC_CONTAINER", "isaac-go2-ros2")
SHARED = Path("/home/ravindu/dataset/navigation_plans")       # = C_SHARED in the container
C_SHARED = "/home/ubuntu/dataset/navigation_plans"
SIM_REPO = "/home/ubuntu/isaac-go2-ros2"
ROS = "source /opt/ros/humble/setup.bash; "


def docker(cmd: str, timeout: float | None = None, user: str | None = None, quiet: bool = True) -> int:
    args = ["docker", "exec"] + (["-u", user] if user else []) + [CONTAINER, "bash", "-lc", cmd]
    out = subprocess.DEVNULL if quiet else None
    try:
        return subprocess.run(args, stdout=out, stderr=out, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return 124


def robot_pose():
    """(x, y, z, yaw) of the Go2 in the sim frame."""
    out = subprocess.run(["docker", "exec", CONTAINER, "bash", "-lc",
                          ROS + f"timeout 20 /usr/bin/python3 {SIM_REPO}/waypoint_follower.py --print_pose 2>/dev/null"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    if not out:
        sys.exit("no /unitree_go2/odom -- is the sim running?")
    x, y, z, yaw = map(float, out[-1].split()[:4])
    if z < 0.25:
        print(f"robot base at z={z:.2f} m: the Go2 has fallen; restart the sim")
        sys.exit(5)
    return x, y, z, yaw


class Recorder:
    """sim_camera_recorder.py in the container, recording depth into SHARED/name."""

    def __init__(self, name: str, extra: str = "", wall_s: float = 900):
        self.name, self.dir = name, SHARED / name
        self.dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / "scripts" / "sim_camera_recorder.py", SHARED / "sim_camera_recorder.py")
        self.cmd = (ROS + f"timeout -s INT {wall_s} /usr/bin/python3 -u {C_SHARED}/sim_camera_recorder.py "
                    f"--out {C_SHARED}/{name} --depth {extra}")

    def run(self, wall_s: float) -> None:
        """Blocking: for recordings that end by themselves (a turn, a back-up).
        The recorder in the container is stopped after wall_s too: a turn
        blocked by furniture never ends by itself."""
        docker(self.cmd.replace("timeout -s INT 900 ", f"timeout -s INT {wall_s:.0f} ", 1), timeout=wall_s + 30)

    def start(self) -> None:
        self.proc = subprocess.Popen(["docker", "exec", CONTAINER, "bash", "-lc", self.cmd],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self) -> None:
        # [s]: the pattern must not match the shell that runs pkill
        docker(f"pkill -INT -f '[s]im_camera_recorder.py --out {C_SHARED}/{self.name} '")
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def integrate(self, grid: ExplorationGrid, keep_depth: bool) -> tuple[int, float]:
        """Adds the recording's depth frames to the grid. Returns (frames,
        metres walked by the odometry of all frames)."""
        if not (self.dir / "camera.json").exists():
            return 0, 0.0
        K, views = load_recording(self.dir)
        for pose, depth in views:
            frame_to_grid(grid, pose, depth, K)
        walked = 0.0
        try:
            xy = np.loadtxt(self.dir / "frames.csv", delimiter=",", skiprows=1, usecols=(2, 3), ndmin=2)
            walked = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        except (OSError, ValueError):
            pass
        if not keep_depth:   # ~1 MB a frame on the small root disk; files belong to the container user
            docker(f"rm -rf {C_SHARED}/{self.name}/depth", user="root")
        return len(views), walked


def camera_ok() -> bool:
    rec = Recorder(f"camcheck_{datetime.now():%Y%m%d_%H%M%S}")
    # 12 s: right after a sim restart the first frames take a few seconds to arrive
    docker(ROS + f"timeout -s INT 12 /usr/bin/python3 -u {C_SHARED}/sim_camera_recorder.py --out {C_SHARED}/{rec.name}",
           timeout=40)
    frames = sorted((rec.dir / "frames").glob("*.jpg"))
    std = float(np.asarray(Image.open(frames[-1]).convert("L"), dtype=float).std()) if frames else 0.0
    docker(f"rm -rf {C_SHARED}/{rec.name}", user="root")
    print(f"camera: {len(frames)} frames, pixel std {std:.1f}")
    return std >= 8


NAV2_WS = os.environ.get("NAV2_WS", "/home/ubuntu/dataset/nav2_eval/repo_ws/install/setup.bash")
NAV2_KILL = ("pkill -INT -f '[g]o2_nav2.launch.py'; sleep 4; "
             "pkill -9 -f '[n]av2_|[d]epth_to_cloud|[l]ifecycle_manager|[s]cene_graph_tf'; true")


class Nav2:
    """Nav2 in the container, with the exploration grid as its map."""

    def __init__(self, run: str):
        self.name = f"{run}_nav2"
        self.dir = SHARED / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / "scripts" / "nav2_goal.py", SHARED / "nav2_goal.py")
        import yaml
        cfg = yaml.safe_load(open(REPO / "ros2" / "scene_graph_nav" / "config" / "nav2_go2.yaml"))
        # gentler turns: the Go2 rolls when the turn rate jumps (it fell turning in place)
        fp = cfg["controller_server"]["ros__parameters"]["FollowPath"]
        # RPP limits each turn command to the MEASURED turn rate + max_angular_accel x 0.1 s. Standing,
        # that is 0 + 0.1 rad/s at 1.0 rad/s2, and the Go2 does not turn at all below ~0.4 rad/s, so
        # the command never grew and the robot stood still until the progress checker gave up. A high
        # limit here lets RPP ask for the full rate; the velocity smoother below does the gentle ramp.
        fp["max_angular_accel"] = 8.0
        vs = cfg["velocity_smoother"]["ros__parameters"]
        vs["max_accel"][2], vs["max_decel"][2] = 1.0, -1.0
        # the map has unknown cells: plan only through known free space
        cfg["global_costmap"]["global_costmap"]["ros__parameters"]["track_unknown_space"] = True
        cfg["planner_server"]["ros__parameters"]["GridBased"]["allow_unknown"] = False
        (self.dir / "params.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (self.dir / "map_00_info.json").write_text(json.dumps({"map_to_sim": np.eye(4).tolist()}))
        self.c_dir = f"{C_SHARED}/{self.name}"

    def write_map(self, grid: ExplorationGrid, n: int) -> str:
        """map_NN.pgm/.yaml for map_server, trinary: occupied 0, free 254, unknown 205."""
        s = grid.state()
        img = np.full(s.shape, 205, np.uint8)
        img[s == FREE] = 254
        img[s == OCCUPIED] = 0
        img = img[::-1]                       # PGM's first row is the highest y
        name = f"map_{n:02d}"
        with open(self.dir / f"{name}.pgm", "wb") as f:
            f.write(f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode() + img.tobytes())
        (self.dir / f"{name}.yaml").write_text(
            f"image: {name}.pgm\nmode: trinary\nresolution: {grid.resolution}\n"
            f"origin: [{grid.origin[0]:.4f}, {grid.origin[1]:.4f}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
        return f"{self.c_dir}/{name}.yaml"

    def start(self, map_yaml: str) -> bool:
        docker(NAV2_KILL)
        log = self.dir / "nav2.log"
        # a clean PATH, as in evaluation/nav2/start_nav2.sh: the login shell puts conda's python first,
        # which has no numpy, and depth_to_cloud.py (#!/usr/bin/env python3) then dies at start, so
        # the costmaps get no live depth
        subprocess.run(["docker", "exec", "-d", CONTAINER, "bash", "-c",
                        "export PATH=/usr/sbin:/usr/bin:/sbin:/bin ROS_DOMAIN_ID=100 "
                        "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; "
                        + ROS + f"source {NAV2_WS}; exec ros2 launch scene_graph_nav go2_nav2.launch.py "
                        f"map:={map_yaml} params_file:={self.c_dir}/params.yaml start_scene_graph_nav:=false "
                        f"> {self.c_dir}/nav2.log 2>&1"])
        for _ in range(90):
            time.sleep(2)
            text = log.read_text(errors="ignore") if log.exists() else ""
            if "Managed nodes are active" in text:
                if "depth_to_cloud.py" in text and "process has died" in text:
                    print("   warning: depth_to_cloud died; Nav2 has no live depth obstacles")
                return True
        print(log.read_text(errors="ignore")[-2000:] if log.exists() else "no nav2 log")
        return False

    def load_map(self, map_yaml: str) -> int:
        return docker(ROS + f"source {NAV2_WS}; timeout 30 ros2 service call /map_server/load_map "
                      f"nav2_msgs/srv/LoadMap \"{{map_url: '{map_yaml}'}}\"", timeout=60)

    def go(self, x: float, y: float, yaw: float, timeout: float = 240) -> int:
        return docker(ROS + f"source {NAV2_WS}; /usr/bin/python3 -u {C_SHARED}/nav2_goal.py "
                      f"{x:.3f} {y:.3f} {yaw:.3f} {timeout:.0f}", timeout=timeout + 60)

    def stop(self) -> None:
        docker(NAV2_KILL)


def write_plan(path: Path, robot, plan) -> None:
    """Follower plan in the sim frame: heading to the next waypoint at each
    one, the viewpoint's heading at the last (the follower turns to it)."""
    pts = [tuple(robot[:2])] + [tuple(p) for p in plan.path_xy[1:]]   # path_xy[0] is the robot's cell
    if len(pts) == 1:
        pts.append(tuple(plan.goal.xy))
    wps = []
    for a, b in zip(pts[:-1], pts[1:]):
        wps.append([a[0], a[1], math.atan2(b[1] - a[1], b[0] - a[0])])
    wps.append([pts[-1][0], pts[-1][1], plan.goal.yaw])
    path.write_text(json.dumps({"room": "exploration", "receptacle_id": None, "waypoints": wps,
                                "success": True, "message": ""}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max_rounds", type=int, default=40)
    ap.add_argument("--no_quality", action="store_true", help="frontiers only, no quality pass")
    ap.add_argument("--hard_radius", type=float, default=None,
                    help="m the explorer keeps from obstacles when it picks reachable viewpoints "
                         "(default 0.25; 0.2 with --nav2, whose costmap checks the Go2's real footprint)")
    ap.add_argument("--soft_radius", type=float, default=None, help="default hard_radius + 0.2")
    ap.add_argument("--pass_tol", type=float, default=0.2)
    ap.add_argument("--spin_rate", type=float, default=0.45,
                    help="rad/s for the start turn; at the recorder's 0.6 the Go2 rolls up to 12-20 deg and fell "
                         "in 2 of 3 starts")
    ap.add_argument("--keep_depth", action="store_true", help="keep the recorders' depth images")
    ap.add_argument("--dataset", action="store_true", help="also run record_dataset.py for the offline mapping")
    ap.add_argument("--nav2", action="store_true", help="walk with Nav2 instead of the waypoint follower")
    ap.add_argument("--goal_timeout", type=float, default=240, help="s per Nav2 goal while exploring frontiers")
    ap.add_argument("--quality_timeout", type=float, default=90,
                    help="s per Nav2 goal in the quality pass: its viewpoints sit in tight spots, and two "
                         "unreachable ones took 8 of 14 minutes at 240 s")
    ap.add_argument("--close_stop", type=float, default=0.85,
                    help="end the quality pass once this share of occupied cells was seen close")
    ap.add_argument("--out_dir", type=Path, default=None)
    args = ap.parse_args()
    if args.hard_radius is None:
        args.hard_radius = 0.2 if args.nav2 else 0.25
    if args.soft_radius is None:
        args.soft_radius = args.hard_radius + 0.2

    run = f"explore_{datetime.now():%Y%m%d_%H%M%S}"
    out = args.out_dir or REPO / "outputs" / "exploration" / run
    out.mkdir(parents=True, exist_ok=True)
    align = SHARED / "explore_identity.json"
    align.write_text(json.dumps({"transform": np.eye(4).tolist()}))

    if not camera_ok():
        print(f"the sim renders grey; restart it (docker restart {CONTAINER})")
        return 6
    dataset = None
    if args.dataset:
        dataset = subprocess.Popen(["docker", "exec", CONTAINER, "bash", "-lc",
                                    ROS + f"/usr/bin/python3 -u {SIM_REPO}/record_dataset.py"],
                                   stdout=open(out / "record_dataset.log", "w"), stderr=subprocess.STDOUT)

    x, y, z, yaw = robot_pose()
    grid = ExplorationGrid.around((x, y), half_size=12.0)
    params = ExploreParams(quality=not args.no_quality, hard_radius=args.hard_radius, soft_radius=args.soft_radius)
    log = {"run": run, "start": [x, y, yaw], "rounds": []}
    t0, walked_total, rc = time.time(), 0.0, 4

    print("== start: turn 360 deg")
    spin = Recorder(f"{run}_00", extra=f"--spin_deg 360 --spin_rate {args.spin_rate}")
    spin.run(150)
    n, w = spin.integrate(grid, args.keep_depth)
    walked_total += w
    print(f"   {n} depth frames; " + "  ".join(f"{k} {v:.2f}" for k, v in coverage(grid).items()))

    nav = None
    if args.nav2:
        nav = Nav2(run)
        if not nav.start(nav.write_map(grid, 0)):
            print("Nav2 did not come up")
            nav.stop()
            return 1
        print("   Nav2 active")

    try:
        for r in range(1, args.max_rounds + 1):
            x, y, z, yaw = robot_pose()
            tp = time.time()
            plan = plan_next(grid, (x, y, yaw), params)
            plan_s = time.time() - tp
            cov = coverage(grid)
            entry = {"round": r, "pose": [x, y, yaw], "plan_s": round(plan_s, 3), "coverage": cov,
                     "walked_m": round(walked_total, 2), "wall_s": round(time.time() - t0, 1)}
            draw(grid, plan, [(x, y)], out / f"round_{r:02d}.png",
                 f"round {r}; free {cov['free_m2']:.1f} m2; walked {walked_total:.1f} m; "
                 f"next: {plan.phase if plan else 'done'}")
            if plan is None:
                log["rounds"].append(entry)
                left = int(frontier_mask(grid.state()).sum())
                print(f"== round {r}: nothing left to explore"
                      + (f" ({left} frontier cells left, none with a reachable viewpoint)" if left else ""))
                rc = 0
                break
            if plan.phase == "quality" and cov["occupied_seen_close"] >= args.close_stop:
                log["rounds"].append(entry)
                print(f"== round {r}: {cov['occupied_seen_close']:.0%} of surfaces seen close; done")
                rc = 0
                break
            g = plan.goal
            entry.update(phase=plan.phase, goal=[*g.xy, g.yaw], gain=g.gain, tour=len(plan.tour))
            print(f"== round {r} ({plan.phase}): viewpoint ({g.xy[0]:.2f}, {g.xy[1]:.2f}) "
                  f"yaw {math.degrees(g.yaw):.0f}, gain {g.gain}, tour {len(plan.tour)}, plan {plan_s:.2f} s")
            if nav is not None:
                nav.load_map(nav.write_map(grid, r))
            else:
                pf = SHARED / f"{run}_plan_{r:02d}.json"
                write_plan(pf, (x, y), plan)
            rec = Recorder(f"{run}_{r:02d}")
            rec.start()
            if nav is not None:
                frc = nav.go(g.xy[0], g.xy[1], g.yaw,
                             timeout=args.quality_timeout if plan.phase == "quality" else args.goal_timeout)
            else:
                frc = docker(ROS + f"/usr/bin/python3 -u {SIM_REPO}/waypoint_follower.py --plan {C_SHARED}/{pf.name} "
                             f"--alignment {C_SHARED}/{align.name} --pass_tol {args.pass_tol} --stop_distance 0",
                             timeout=600)
            time.sleep(2.0)                     # a few frames standing at the viewpoint
            rec.stop()
            n, w = rec.integrate(grid, args.keep_depth)
            walked_total += w
            entry.update(follower_rc=frc, frames=n)
            xa, ya, _, _ = robot_pose()
            if frc != 0 or math.hypot(xa - g.xy[0], ya - g.xy[1]) > 0.5:
                params.skip_xy.append(list(g.xy))
                if nav is not None:     # Nav2 already ran its recoveries (back-up included)
                    print(f"   did not reach it (Nav2 exit {frc}); skipping this viewpoint")
                    log["rounds"].append(entry)
                    continue
                print(f"   did not reach it (follower exit {frc}); skipping this viewpoint, backing up")
                back = Recorder(f"{run}_{r:02d}b", extra=f"--drive_m -{os.environ.get('SEARCH_BACKUP_M', '0.5')}")
                back.run(60)
                walked_total += back.integrate(grid, args.keep_depth)[1]
            log["rounds"].append(entry)
            (out / "log.json").write_text(json.dumps(log, indent=1))
    except SystemExit as e:          # robot_pose(): the Go2 fell (5)
        rc = e.code
        raise
    finally:
        if nav is not None:
            nav.stop()
        if dataset is not None:
            docker("pkill -INT -f '[r]ecord_dataset.py'")
            dataset.wait(timeout=60)
        log.update(walked_m=round(walked_total, 2), wall_s=round(time.time() - t0, 1), coverage=coverage(grid),
                   exit=rc)
        (out / "log.json").write_text(json.dumps(log, indent=1))
        np.savez_compressed(out / "grid.npz", logodds=grid.logodds, close_seen=grid.close_seen,
                            origin=np.asarray(grid.origin), resolution=grid.resolution)
    print(f"done (exit {rc}): walked {walked_total:.1f} m in {time.time() - t0:.0f} s; outputs in {out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())

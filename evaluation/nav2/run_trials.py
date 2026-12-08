"""A* + waypoint follower vs Nav2 on the Go2 in Isaac Sim (Replica room_0).

Both methods get the same prior map (the scene graph's voxel map, recorded
before any change) and ground-truth localisation. Nav2 also sees the ZED depth
camera. Conditions:
  static   the room as mapped
  changed  basket_75 moved into the table-sofa gap after mapping (all A* paths use it)

Per trial: set the layout, drive the robot to the start with Nav2 (not
measured), clear Nav2's costmaps (no memory of earlier trials), then run the
method and log odometry. Results go to results/$TRIALS_FILE (default trials.jsonl).

Run inside the container, with Nav2 up (start_nav2.sh). Arguments filter the
trials by key, e.g. `run_trials.py nav2` runs only the Nav2 trials.
"""
import json, math, os, subprocess, sys, threading, time
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry

# Paths inside the isaac-go2-ros2 container: this folder, and the sim repo.
D = os.environ.get("NAV2_EVAL_DIR", os.path.dirname(os.path.abspath(__file__)))
SIM = os.environ.get("SIM_REPO", "/home/ubuntu/isaac-go2-ros2")
OUT = os.path.join(D, "results")
# Set B (L*): open left part of the room, A* with the repo default margin 0.4 m;
# changed = basket_75 dropped on all three paths. Set A (T*): across the room's
# narrow gaps, static only; the default A* cannot reach these goals (its margin
# disconnects the room), so A* runs with margin 0.2 m.
TASKS = {"L1": ((0.4, -0.6), (0.4, 2.7)), "L2": ((1.0, 2.7), (0.0, -0.5)), "L3": ((-0.1, 2.5), (1.1, -0.5)),
         "T1": ((0.3, 1.0), (6.3, -0.4)), "T2": ((0.3, 2.6), (4.1, 0.5)), "T3": ((6.2, 2.5), (0.0, -0.5))}
MARGIN = {"L": "0.4", "T": "0.2"}
BLOCK = {"id": "basket_75", "x": 0.55, "y": 1.05, "half": (0.21, 0.211)}
SUCCESS_M = 0.5          # final position within this of the goal
TIMEOUT_SIM_S = 110.0    # per trial
CONTACT_M = 0.22         # robot centre this close to the block's box edge (reported only)
BODY = (0.36, 0.19)      # Go2 half length, half width (legs included), m
TOUCH_M = 0.02           # body this close to the block counts as a collision: the run is stopped


def body_hits_block(x, y, yaw):
    """True if the Go2's body rectangle comes within TOUCH_M of the block's box."""
    bx, by, (hx, hy) = BLOCK["x"], BLOCK["y"], BLOCK["half"]
    c, s = math.cos(yaw), math.sin(yaw)
    for i in range(-6, 7):
        for j in range(-3, 4):
            u, v = BODY[0] * i / 6, BODY[1] * j / 3
            px, py = x + c * u - s * v, y + s * u + c * v
            if abs(px - bx) <= hx + TOUCH_M and abs(py - by) <= hy + TOUCH_M:
                return True
    return False
PLAN = os.path.join(D, "plan_{task}_m{m}.json")


def trials():
    order = []
    for task in TASKS:
        order.append((task, "static", 0, "astar"))
        order.append((task, "static", 0, "nav2"))
        if task.startswith("L"):
            for rep in range(2):
                order.append((task, "changed", rep, "astar"))
                order.append((task, "changed", rep, "nav2"))
    return order


class Runner:
    def __init__(self):
        rclpy.init()
        self.n = rclpy.create_node("nav_eval", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.pose = None
        self.log = None
        self.watch = False       # collision monitor on (changed layout, during a trial)
        self.hit = False
        self.lock = threading.Lock()
        self.n.create_subscription(Odometry, "/unitree_go2/odom", self.on_odom, 50)
        self.ac = ActionClient(self.n, NavigateToPose, "navigate_to_pose")
        self.clear = [self.n.create_client(ClearEntireCostmap, s) for s in
                      ("/global_costmap/clear_entirely_global_costmap", "/local_costmap/clear_entirely_local_costmap")]
        ex = MultiThreadedExecutor()
        ex.add_node(self.n)
        threading.Thread(target=ex.spin, daemon=True).start()
        self.ac.wait_for_server(timeout_sec=30)
        while self.pose is None:
            time.sleep(0.1)

    def now(self):
        return self.n.get_clock().now().nanoseconds / 1e9

    def on_odom(self, m):
        p = m.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        with self.lock:
            self.pose = (t, p.position.x, p.position.y, yaw)
            if self.log is not None:
                self.log.append(self.pose)
            if self.watch and not self.hit and body_hits_block(p.position.x, p.position.y, yaw):
                self.hit = True

    def clear_costmaps(self):
        for c in self.clear:
            c.wait_for_service(timeout_sec=5)
            f = c.call_async(ClearEntireCostmap.Request())
            t = time.time()
            while not f.done() and time.time() - t < 5:
                time.sleep(0.05)

    def nav2_goal(self, x, y, yaw, timeout_sim):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = x, y
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        f = self.ac.send_goal_async(g)
        while not f.done():
            time.sleep(0.05)
        gh = f.result()
        if not gh.accepted:
            return "REJECTED"
        rf = gh.get_result_async()
        t0 = self.now()
        while not rf.done():
            if self.watch and self.hit:
                cf = gh.cancel_goal_async()
                t = time.time()
                while not cf.done() and time.time() - t < 10:
                    time.sleep(0.05)
                return "COLLISION"
            if self.now() - t0 > timeout_sim:
                cf = gh.cancel_goal_async()
                t = time.time()
                while not cf.done() and time.time() - t < 10:
                    time.sleep(0.05)
                time.sleep(2)
                return "TIMEOUT"
            time.sleep(0.1)
        return {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(rf.result().status, str(rf.result().status))

    def move(self, *args):
        r = subprocess.run(["/usr/bin/python3", "move_sim_objects.py", *args], cwd=SIM, capture_output=True,
                           text=True, timeout=120)
        return r.stdout.strip().splitlines()[-2:] if r.stdout else r.stderr[-300:]

    def to_start(self, task):
        (sx, sy), (gx, gy) = TASKS[task]
        yaw = math.atan2(gy - sy, gx - sx)
        for attempt in range(3):
            self.clear_costmaps()
            res = self.nav2_goal(sx, sy, yaw, 150.0)
            _, x, y, _ = self.pose
            if math.hypot(x - sx, y - sy) < 0.35:
                return True
            print(f"  reset attempt {attempt}: {res}, at ({x:.2f}, {y:.2f}); backing out", flush=True)
            subprocess.run(["/usr/bin/python3", os.path.join(D, "raw_cmd.py"), "-0.3", "0", "6"], timeout=60)
        return False

    def run_astar(self, task):
        p = PLAN.format(task=task, m=MARGIN[task[0]])
        cmd = ["/usr/bin/python3", "-u", os.path.join(SIM, "waypoint_follower.py"), "--plan", p,
               "--alignment", os.path.join(D, "gravity_alignment.json"), "--stop_distance", "0",
               "--no_face_goal", "--stall_time", "20", "--log", "/tmp/follower_log.csv"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        t0, out = self.now(), []
        threading.Thread(target=lambda: out.extend(proc.stdout), daemon=True).start()
        while proc.poll() is None:
            if self.watch and self.hit:
                proc.terminate()
                proc.wait(10)
                return "COLLISION", out
            if self.now() - t0 > TIMEOUT_SIM_S:
                proc.terminate()
                proc.wait(10)
                subprocess.run(["/usr/bin/python3", os.path.join(D, "raw_cmd.py"), "0", "0", "1"], timeout=30)
                return "TIMEOUT", out
            time.sleep(0.2)
        text = "".join(out)
        status = "SUCCEEDED" if "reached target" in text else "ABORTED"
        return status, out

    def trial(self, task, cond, rep, method):
        (sx, sy), (gx, gy) = TASKS[task]
        with self.lock:
            self.log = []
            self.hit = False
            self.watch = cond == "changed"
        t0 = self.now()
        if method == "nav2":
            status = self.nav2_goal(gx, gy, math.atan2(gy - sy, gx - sx), TIMEOUT_SIM_S)
            detail = ""
        else:
            status, out = self.run_astar(task)
            detail = " | ".join(l.strip() for l in out[-4:])
        t1 = self.now()
        with self.lock:
            self.watch = False
            self.hit = False
        if status == "COLLISION":   # stop, then back off the block so the robot stays upright
            subprocess.run(["/usr/bin/python3", os.path.join(D, "raw_cmd.py"), "0", "0", "2"], timeout=30)
            subprocess.run(["/usr/bin/python3", os.path.join(D, "raw_cmd.py"), "-0.3", "0", "5"], timeout=30)
        time.sleep(1.0)
        with self.lock:
            log, self.log = self.log, None
        xs = [(p[1], p[2]) for p in log]
        path = sum(math.dist(a, b) for a, b in zip(xs, xs[1:]))
        ex, ey = xs[-1] if xs else (float("nan"),) * 2
        err = math.hypot(ex - gx, ey - gy)
        bx, by, (hx, hy) = BLOCK["x"], BLOCK["y"], BLOCK["half"]
        clear = min((math.hypot(max(abs(x - bx) - hx, 0), max(abs(y - by) - hy, 0)) for x, y in xs),
                    default=float("nan")) if cond == "changed" else None
        rec = {"task": task, "cond": cond, "rep": rep, "method": method, "status": status,
               "astar_margin": MARGIN[task[0]] if method == "astar" else None,
               "success": status == "SUCCEEDED" and err <= SUCCESS_M, "final_err_m": round(err, 3),
               "time_sim_s": round(t1 - t0, 1), "path_m": round(path, 2),
               "min_clear_to_block_m": None if clear is None else round(clear, 3),
               "contact": None if clear is None else (clear < CONTACT_M or status == "COLLISION"),
               "detail": detail[-400:], "traj": [[round(p[0], 2), round(p[1], 3), round(p[2], 3)] for p in log[::3]]}
        return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[1:]
    done = set()
    path = os.path.join(OUT, os.environ.get("TRIALS_FILE", "trials.jsonl"))
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            done.add(f"{d['task']}-{d['cond']}-{d['rep']}-{d['method']}")
    r = Runner()
    layout = None
    for task, cond, rep, method in trials():
        key = f"{task}-{cond}-{rep}-{method}"
        if (only and not any(o in key for o in only)) or key in done:
            continue
        print(f"== {key}", flush=True)
        want = cond
        if want != layout:
            args = ["--move", f"{BLOCK['id']}={BLOCK['x']},{BLOCK['y']},0", "--force"] if want == "changed" \
                else ["--move", f"{BLOCK['id']}=home"]
            print("  layout:", r.move(*args), flush=True)
            layout = want
        if not r.to_start(task):
            print("  could not reach start, skipped", flush=True)
            continue
        r.clear_costmaps()
        time.sleep(2)
        rec = r.trial(task, cond, rep, method)
        print(f"  {rec['status']} success={rec['success']} err={rec['final_err_m']} t={rec['time_sim_s']}s "
              f"path={rec['path_m']} clear={rec['min_clear_to_block_m']} {rec['detail'][-160:]}", flush=True)
        with open(os.path.join(OUT, os.environ.get("TRIALS_FILE", "trials.jsonl")), "a") as f:
            f.write(json.dumps(rec) + "\n")
    print("layout:", r.move("--move", f"{BLOCK['id']}=home"), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

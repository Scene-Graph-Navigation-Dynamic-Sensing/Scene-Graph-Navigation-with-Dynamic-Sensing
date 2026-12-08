"""Escape test: can Nav2 drive the Go2 out of a tight spot near furniture?

The A* baseline leaves the robot in two tight spots in room_0 (seen in the
main run): T1 stalls in the coffee table-sofa gap, T2 ends boxed in east of
the coffee table. Each escape trial: Nav2 drives to the task start, A* runs
(the robot ends up jammed), then ONE Nav2 goal back to the task start, with
no manual help. Scored: reached (<= 0.5 m), sim time, path. Usage:
  escape_test.py LABEL N   (LABEL names the Nav2 config, e.g. mppi or rpp)
"""
import json, math, os, sys, time
sys.argv, args = sys.argv[:1], sys.argv[1:]
import run_trials as rt

ESCAPE_TIMEOUT = 150.0
label, n = args[0], int(args[1])
r = rt.Runner()
print("layout:", r.move("--move", f"{rt.BLOCK['id']}=home"), flush=True)
for rep in range(n):
    for task in ("T2", "T1"):
        (sx, sy), _ = rt.TASKS[task]
        print(f"== escape {task} {label} rep {rep}", flush=True)
        if not r.to_start(task):
            print("  could not reach start, skipped", flush=True)
            continue
        status, _ = r.run_astar(task)
        _, jx, jy, jyaw = r.pose
        print(f"  A* {status}, robot at ({jx:.2f}, {jy:.2f}, {math.degrees(jyaw):.0f} deg)", flush=True)
        if not label.endswith("keep"):   # "keep": Nav2 keeps what the camera saw while A* drove (as on a real robot)
            r.clear_costmaps()
        time.sleep(2)
        with r.lock:
            r.log = []
        t0 = r.now()
        res = r.nav2_goal(sx, sy, math.atan2(jy - sy, jx - sx) + math.pi, ESCAPE_TIMEOUT)
        t1 = r.now()
        time.sleep(1)
        with r.lock:
            log, r.log = r.log, None
        xs = [(p[1], p[2]) for p in log]
        ex, ey = xs[-1] if xs else (jx, jy)
        err = math.hypot(ex - sx, ey - sy)
        rec = {"test": "escape", "task": task, "config": label, "rep": rep, "jam": [round(jx, 2), round(jy, 2)],
               "status": res, "success": res == "SUCCEEDED" and err <= rt.SUCCESS_M, "final_err_m": round(err, 3),
               "time_sim_s": round(t1 - t0, 1), "path_m": round(sum(math.dist(a, b) for a, b in zip(xs, xs[1:])), 2),
               "traj": [[round(p[0], 2), round(p[1], 3), round(p[2], 3)] for p in log[::3]]}
        print(f"  escape {res} success={rec['success']} err={rec['final_err_m']} t={rec['time_sim_s']}s path={rec['path_m']}", flush=True)
        with open(os.path.join(rt.OUT, "escape.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
print("done", flush=True)

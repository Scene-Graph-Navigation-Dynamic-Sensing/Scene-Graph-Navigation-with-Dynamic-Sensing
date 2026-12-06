"""Charts for the Nav2 vs A* note. Usage: make_plots.py RESULTS_DIR MAP_DIR OUT_DIR"""
import json, sys, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

RES, MAPD, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
ASTAR, NAV2 = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 150})
L = [json.loads(l) for l in open(os.path.join(RES, "trials.jsonl"))]
TASKS = {"L1": ((0.4, -0.6), (0.4, 2.7)), "L2": ((1.0, 2.7), (0.0, -0.5)), "L3": ((-0.1, 2.5), (1.1, -0.5)),
         "T1": ((0.3, 1.0), (6.3, -0.4)), "T2": ((0.3, 2.6), (4.1, 0.5)), "T3": ((6.2, 2.5), (0.0, -0.5))}
BASKET = (0.55, 1.05, 0.21, 0.211)
TABLE = (2.983, 0.609, 4.42, 1.437)

raw = open(os.path.join(MAPD, "prior_map.pgm"), "rb").read()
m = re.match(rb"P5\s+(\d+)\s+(\d+)\s+(\d+)\s", raw)
w, h = int(m.group(1)), int(m.group(2))
img = np.frombuffer(raw[m.end():], np.uint8).reshape(h, w)
y = open(os.path.join(MAPD, "prior_map.yaml")).read()
ox, oy = [float(v) for v in re.search(r"origin: \[([-\d.]+), ([-\d.]+)", y).groups()]
ext = (ox, ox + w * 0.05, oy, oy + h * 0.05)

def room(ax, basket=False, table=True):
    ax.imshow(np.where(img < 100, 0.55, 1.0), cmap="gray", vmin=0, vmax=1, extent=ext, origin="upper",
              interpolation="nearest")
    if table:
        ax.add_patch(Rectangle((TABLE[0], TABLE[1]), TABLE[2] - TABLE[0], TABLE[3] - TABLE[1], fill=False,
                               ls="--", lw=1, ec=INK2))
        ax.text(TABLE[2] + 0.08, TABLE[1] + 0.1, "coffee table\n(missing\nfrom map)", ha="left",
                va="bottom", fontsize=7, color=INK2)
    if basket:
        bx, by, hx, hy = BASKET
        ax.add_patch(Rectangle((bx - hx, by - hy), 2 * hx, 2 * hy, color=INK, alpha=0.85))
        ax.text(bx + hx + 0.08, by, "basket\n(moved after mapping)", va="center", fontsize=7, color=INK)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

def traj(ax, d, color, label):
    t = np.array(d["traj"])
    if len(t):
        ax.plot(t[:, 1], t[:, 2], color=color, lw=2, label=label, solid_capstyle="round")
        if d["status"] in ("COLLISION", "ABORTED", "TIMEOUT"):
            ax.plot(t[-1, 1], t[-1, 2], "x", color=color, ms=9, mew=2.5)

def endpoints(ax, task):
    (sx, sy), (gx, gy) = TASKS[task]
    ax.plot(sx, sy, "o", ms=8, mfc="white", mec=INK, mew=1.5)
    ax.plot(gx, gy, "*", ms=13, color=INK)

def pick(task, cond, method, rep=0):
    r = [d for d in L if d["task"] == task and d["cond"] == cond and d["method"] == method and d["rep"] == rep]
    return r[0] if r else None

# 1. basket on the path
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, task in zip(axs, ["L1", "L2", "L3"]):
    room(ax, basket=True, table=False)
    traj(ax, pick(task, "changed", "astar"), ASTAR, "A* + waypoint follower")
    traj(ax, pick(task, "changed", "nav2"), NAV2, "Nav2")
    endpoints(ax, task)
    ax.set_xlim(-0.95, 2.6); ax.set_ylim(-1.25, 3.4)
    ax.set_title(f"{task}: basket on the path (run 1)", loc="left")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.text(0.5, -0.07, "o start   * goal   x where the run ended without reaching the goal (collision / stall)",
         ha="center", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUT, "paths_basket.png"), bbox_inches="tight"); plt.close(fig)

# 2. cross-room, unchanged room
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, task in zip(axs, ["T1", "T2", "T3"]):
    room(ax)
    traj(ax, pick(task, "static", "astar"), ASTAR, "A* + waypoint follower (margin 0.2 m)")
    traj(ax, pick(task, "static", "nav2"), NAV2, "Nav2")
    endpoints(ax, task)
    ax.set_title(f"{task}: across the room, unchanged", loc="left")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUT, "paths_cross_room.png"), bbox_inches="tight"); plt.close(fig)

# 3. success by situation
groups = [("Basket on path\n(6 runs each)", lambda d: d["cond"] == "changed"),
          ("Unchanged, open area\n(3 tasks)", lambda d: d["task"][0] == "L" and d["cond"] == "static"),
          ("Unchanged, narrow gaps\n(3 tasks)", lambda d: d["task"][0] == "T")]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
x = np.arange(len(groups)); bw = 0.36
for k, (meth, col, lab) in enumerate([("astar", ASTAR, "A* + waypoint follower"), ("nav2", NAV2, "Nav2")]):
    vals, ns = [], []
    for _, f in groups:
        ds = [d for d in L if f(d) and d["method"] == meth]
        vals.append(100 * sum(d["success"] for d in ds) / len(ds)); ns.append((sum(d["success"] for d in ds), len(ds)))
    bars = ax.bar(x + (k - 0.5) * (bw + 0.02), vals, bw, color=col, label=lab)
    for b, (s, n) in zip(bars, ns):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{s}/{n}", ha="center", fontsize=9, color=INK)
ax.set_xticks(x, [g[0] for g in groups]); ax.set_ylim(0, 115); ax.set_ylabel("Goals reached (%)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Goals reached, by situation", loc="left"); ax.legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.12))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "success.png"), bbox_inches="tight"); plt.close(fig)

# 4. time and path where both reached the goal (two charts, one axis each)
tasks = ["L1", "L2", "L3", "T2"]
for key, fname, xl, title in [("time_sim_s", "time.png", "Time to goal (s, robot time)", "Time to goal, both methods reached it"),
                              ("path_m", "path_length.png", "Path driven (m)", "Path length, both methods reached it")]:
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    yy = np.arange(len(tasks))
    for k, (meth, col, lab) in enumerate([("astar", ASTAR, "A* + waypoint follower"), ("nav2", NAV2, "Nav2")]):
        v = [pick(t, "static", meth)[key] for t in tasks]
        bars = ax.barh(yy + (k - 0.5) * 0.38, v, 0.36, color=col, label=lab)
        for b, val in zip(bars, v):
            ax.text(b.get_width() + 0.01 * max(v), b.get_y() + b.get_height() / 2, f"{val:g}", va="center", fontsize=8, color=INK)
    ax.set_yticks(yy, [t + " (unchanged)" for t in tasks]); ax.invert_yaxis()
    ax.set_xlabel(xl); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title(title, loc="left"); ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), bbox_inches="tight"); plt.close(fig)
print("ok", sorted(os.listdir(OUT)))

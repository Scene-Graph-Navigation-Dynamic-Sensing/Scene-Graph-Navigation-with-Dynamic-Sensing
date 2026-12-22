#!/usr/bin/env python3
"""Figures for the draft paper (paper/main.tex). Data in paper/data/ (copied from the server's runs):
layout 0 of the Isaac Sim H3 trials (room_0), the room_0 memory, the H4 prompt-growth fit.
Numbers for the depth budget are the measured values in docs/research_plan_unrecognised_changes.md.

    python3 paper/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
D, F = HERE / "data", HERE / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
BLUE, ORANGE, GREEN, RED, GREY = "#1f5fa8", "#d9822b", "#2e8b57", "#c0392b", "#8a94a3"
HOME = {"basket_75": (2.36, 2.71), "pot_43": (3.50, 1.07), "candle_79": (-0.58, 0.52), "vase_45": (-0.62, 1.82)}
NAME = {"basket_75": "basket", "pot_43": "jar", "candle_79": "figurine", "vase_45": "vase"}
# Replica labels pot_43 "pot" and candle_79 "candle"; they look like a ceramic jar and a bird figurine


def pipeline():
    fig, ax = plt.subplots(figsize=(7.1, 1.75))
    ax.set_xlim(0, 100); ax.set_ylim(0, 24); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3f9", ec=BLUE, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6,
                fontweight="bold" if bold else "normal", wrap=True)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333"))

    box(0.5, 13, 13, 9, "Memory\nscene graph\n+ voxel map")
    box(0.5, 1.5, 13, 9, "New visit\nRGB-D + poses")
    box(18, 7, 17, 11, "Per-voxel evidence\nhit / seen-through /\noccluded, " r"$\sigma(z)$")
    box(40, 15.5, 18, 7, "Named changes\n(detections: moved, added)", fc="#f4f4f4", ec=GREY)
    box(40, 1, 18, 13, "Recognition-free\nhypotheses\nanonymous objects\nvanished / appeared\n(seen-empty test)",
        fc="#fff4e8", ec=ORANGE, bold=False)
    box(63, 7, 16, 11, "Change-centric\ncompact prompt\n+ search ranking", fc="#fff4e8", ec=ORANGE)
    box(84, 7, 15.5, 11, "LLM planner +\nNav2 object search\n(Go2)")
    arrow(13.8, 17.5, 17.6, 14); arrow(13.8, 6, 17.6, 10)
    arrow(35.3, 14.5, 39.6, 18.5); arrow(35.3, 10.5, 39.6, 7.5)
    arrow(58.3, 18.5, 62.6, 14.5); arrow(58.3, 7.5, 62.6, 10.5); arrow(79.3, 12.5, 83.6, 12.5)
    ax.text(49, 0.0, "this work", ha="center", va="top", fontsize=6.5, color=ORANGE, style="italic")
    fig.savefig(F / "pipeline.pdf", bbox_inches="tight"); plt.close(fig)


def topdown():
    hyp = json.loads((D / "outputs/scene_graphs/h3L0_upd_hypotheses.json").read_text())["hypotheses"]
    lay = json.loads((D / "h3/trials/h3L0/layout.json").read_text())
    floor = json.loads((D / "h3/seen_floor.json").read_text())
    mem = json.loads((D / "mem_centroids.json").read_text())
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    c = floor["cell"]
    for cell in floor["cells"]:
        if cell["frames"] >= 3:
            ax.add_patch(Rectangle((cell["x"] - c / 2, cell["y"] - c / 2), c, c, fc="#dfe9d6", ec="none", zorder=0))
    xs = [v[0] for k, v in mem.items() if not k.startswith(("floor", "wall", "ceiling"))]
    ys = [v[1] for k, v in mem.items() if not k.startswith(("floor", "wall", "ceiling"))]
    ax.scatter(xs, ys, s=6, c=GREY, zorder=1, label="memory objects")
    for oid, name in NAME.items():
        hx, hy = HOME[oid]; nx, ny = lay["moved"][oid][:2]
        ax.annotate("", xy=(nx, ny), xytext=(hx, hy), arrowprops=dict(arrowstyle="->", lw=0.6, color="#555", ls="--"),
                    zorder=2)
        ax.scatter([nx], [ny], marker="*", s=55, c="k", zorder=4)
        ax.text(nx + 0.08, ny + 0.1, name, fontsize=6.3, zorder=5)
    for h in hyp:
        x, y = h["centroid"][:2]
        if h["kind"] == "appeared":
            ax.scatter([x], [y], s=120, facecolors="none", edgecolors=ORANGE, lw=1.4, zorder=3)
        elif h["kind"] == "vanished":
            ax.scatter([x], [y], marker="x", s=55, c=RED, lw=1.4, zorder=3)
    ax.scatter([], [], marker="*", s=40, c="k", label="true new place")
    ax.scatter([], [], s=60, facecolors="none", edgecolors=ORANGE, lw=1.4, label="appeared hypothesis")
    ax.scatter([], [], marker="x", s=40, c=RED, label="vanished hypothesis")
    ax.add_patch(Rectangle((0, 0), 0, 0, fc="#dfe9d6", label="floor seen empty by memory"))
    ax.set_aspect("equal"); ax.set_xlim(-1.0, 7.0); ax.set_ylim(-1.3, 3.6)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, handletextpad=0.3,
              columnspacing=0.8)
    fig.savefig(F / "layout0_topdown.pdf", bbox_inches="tight"); plt.close(fig)


def frame():
    img = plt.imread(D / "h3/trials/h3L0/raw/rgb/000006.jpg")
    T = np.loadtxt(D / "h3/trials/h3L0/raw/poses/000006.txt"); w2c = np.linalg.inv(T)
    K = np.array([[448.0, 0, 640.0], [0, 448.0, 360.0], [0, 0, 1]])
    lay = json.loads((D / "h3/trials/h3L0/layout.json").read_text())
    fig, ax = plt.subplots(figsize=(3.45, 1.94))
    ax.imshow(img); ax.axis("off")
    for oid, name in NAME.items():
        x, y = lay["moved"][oid][:2]
        p = w2c[:3, :3] @ np.array([x, y, 0.08]) + w2c[:3, 3]
        if p[2] <= 0.2:
            continue
        u, v = (K @ p)[:2] / p[2]
        if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
            dx, dy = {"basket": (-330, -170), "jar": (180, -60), "figurine": (-360, -40)}.get(name, (60, -140))
            ax.annotate(f"{name} (moved)", xy=(u, v), xytext=(u + dx, v + dy), color="w", fontsize=6.5,
                        arrowprops=dict(arrowstyle="->", color="w", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.2", fc="k", alpha=0.6, ec="none"))
    fig.savefig(F / "layout0_frame.pdf", bbox_inches="tight", dpi=200); plt.close(fig)


def depth_budget():
    z = np.array([1.0, 2.0, 3.0])
    rows = {"perfect depth + perfect poses": [0.01, 0.01, 0.01], "perfect depth + DROID-SLAM": [0.07, 0.13, 0.18],
            "DA3 + perfect poses": [0.22, 0.44, 0.65], "DA3 + DROID-SLAM": [0.29, 0.58, 0.86],
            # five real Go2 recordings, 142 pairs (measure_depth_noise.py --raw run_2 explore_6 7 9 11, 2026-12-22)
            "real ZED 2i, views aligned": [0.016, 0.054, 0.104], "real ZED 2i + robot poses": [0.15, 0.24, 0.27]}
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for (k, v), c, m, ls in zip(rows.items(), [GREEN, BLUE, ORANGE, RED, "k", "0.45"], "osD^vP", ["-"] * 4 + ["-."] * 2):
        ax.plot(z, np.array(v) * 100, marker=m, ms=3.5, lw=1.1, c=c, ls=ls, label=k)
    zz = np.linspace(0.8, 3.2, 50)
    ax.plot(zz, 2 * (0.005 + 0.06 * zz + 0.01 * zz ** 2) * 100, "k--", lw=1.0, label=r"covis default tolerance")
    ax.plot(zz, 2 * (0.005 + 0.01 * zz + 0.002 * zz ** 2) * 100, "k:", lw=1.0, label="our tolerance")
    ax.set_ylim(0, 135)
    ax.set_xlabel("depth z (m)"); ax.set_ylabel(r"$2\sigma$ residual (cm)"); ax.set_xlim(0.8, 3.2)
    ax.grid(alpha=0.3, lw=0.4); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.6, columnspacing=1.0)
    fig.savefig(F / "depth_budget.pdf", bbox_inches="tight"); plt.close(fig)


def growth():
    g = json.loads((D / "h4_grounding/growth.json").read_text())
    n = np.array([r["objects"] for r in g], float)
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    for key, c, lab in (("full", RED, "full Room JSON"), ("compact_all", BLUE, "compact, every object"),
                        ("compact", ORANGE, "compact, top-10 relevant")):
        y = np.array([r[key] for r in g], float)
        b, a = np.polyfit(np.log(n), np.log(y), 1)
        ax.scatter(n, y, s=5, c=c, alpha=0.6)
        xx = np.geomspace(n.min(), n.max(), 50)
        ax.plot(xx, np.exp(a) * xx ** b, c=c, lw=1.1, label=f"{lab}: $b$ = {b:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("objects in the graph"); ax.set_ylabel("prompt tokens")
    ax.grid(alpha=0.3, lw=0.4, which="both"); ax.legend(frameon=False, loc="upper left")
    fig.savefig(F / "prompt_growth.pdf", bbox_inches="tight"); plt.close(fig)


def placeholder(name, text):
    fig, ax = plt.subplots(figsize=(3.45, 1.7))
    ax.add_patch(Rectangle((0.02, 0.04), 0.96, 0.92, fc="#fdf3e7", ec=ORANGE, lw=1.2, ls="--"))
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=8, color="#8a4b0f")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.savefig(F / name, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    pipeline(); topdown(); frame(); depth_budget(); growth()
    placeholder("todo_h3_results.pdf", "TODO: H3 search success and path length\n(named only / + hypotheses / B3 baseline)\n"
                "per target group, 10-12 layouts, McNemar p")
    placeholder("todo_real_robot.pdf", "TODO: real Go2 + ZED 2i trial\n(lab change, appeared hypothesis, search path)")
    print(sorted(p.name for p in F.iterdir()))

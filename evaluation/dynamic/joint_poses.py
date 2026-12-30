#!/usr/bin/env python3
"""Where the pose error of a real visit sits (in the memory, in the new visit or between them), and how much of it one
joint correction of all frames takes out, measured on frame pairs the correction never saw.

--measure: SuperPoint + LightGlue between nearby views (memory-memory, new-new, new-memory), both lifted to 3D with their
own depth, one rigid motion per pair by RANSAC. --solve: a pose graph over all frames; edges are 80 % of those pairs plus
the robot's own motion between consecutive frames; robust least squares, the first memory frame fixed.
The error of a pair is the median distance between its matched points when both are placed by the poses in question.

    python evaluation/dynamic/joint_poses.py --run h3b_explore_9_frame --new h3b_explore_9_new --out <dir> --measure --shard 0/2
    python evaluation/dynamic/joint_poses.py --run h3b_explore_9_frame --new h3b_explore_9_new --out <dir> --solve
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "dynamic_updates/covis_gate", REPO / "dynamic_updates/projection_method", REPO / "dynamic_updates/dovsg_method"):
    sys.path.insert(0, str(p))
KINDS = ("memory-memory", "new-new", "new-memory")


def place(P: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x @ P[:3, :3].T + P[:3, 3]


def pair_error(e: dict, A: np.ndarray, B: np.ndarray) -> float:
    return float(np.median(np.linalg.norm(place(A[e["i"]], e["s"]) - place(B[e["j"]], e["d"]), axis=1)))


def load(a):
    import run_projection_update as PR
    run = REPO / "outputs/covis_gate" / a.run
    s = json.loads((run / "summary.json").read_text())
    mem = PR.MemoryFrames(REPO / "data/processed" / s["memory"])
    new = PR.MemoryFrames(REPO / "data/processed" / a.new)
    final = np.load(run / "1_relocalization/final_poses.npy")
    return s, mem, new, final


def measure(a) -> None:
    import yaml
    from object_fusion._dovsg_import import ensure_dovsg_importable
    cfg = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
    from relocalize import AnchorMatcher, ransac_umeyama
    from run_projection_update import lift
    t0 = time.time()
    s, mem, new, _ = load(a)
    M = {"m": AnchorMatcher(mem, None, None, s["settings"])}
    M["n"] = AnchorMatcher(new, None, None, s["settings"])
    V = {"m": mem, "n": new}
    todo = []
    for kind, x, y in zip(KINDS, "mnn", "mnm"):
        for i in range(len(V[x].names)):
            P, Q = V[x].poses[i], V[y].poses
            ang = np.degrees(np.arccos(np.clip(Q[:, :3, 2] @ P[:3, 2], -1, 1)))
            cost = np.linalg.norm(Q[:, :3, 3] - P[:3, 3], axis=1) + ang / 40
            ok = ang < 50
            if x == y:                      # each pair once, and not the frames just before and after
                ok &= np.arange(len(Q)) > i + 5
            c = np.flatnonzero(ok)
            todo += [(kind, x, y, i, int(j)) for j in c[np.argsort(cost[c])][:a.per_frame]]
    k, n = (int(v) for v in a.shard.split("/"))
    out = []
    for kind, x, y, i, j in todo[k::n]:
        ki, kj = M[y].match(M[x].mem_feature(i), j)
        if len(ki) < 30:
            continue
        S, vs = lift(ki, *V[x].geometry(i))
        D, vd = lift(kj, *V[y].geometry(j))
        ok = vs & vd & (S[:, 2] < 4) & (D[:, 2] < 4)
        if ok.sum() < 30:
            continue
        S, D = S[ok], D[ok]
        T, inl, _ = ransac_umeyama(S, D, 0.05, False)
        if T is None or inl.sum() < max(30, 0.35 * len(S)):
            continue
        r = np.random.default_rng(0).permutation(np.flatnonzero(inl))[:150]
        res = np.linalg.norm(place(np.asarray(T), S[r]) - D[r], axis=1)
        out.append({"kind": kind, "i": i, "j": j, "T": np.asarray(T, float), "s": S[r], "d": D[r], "inliers": int(inl.sum()),
                    "residual": float(np.median(res))})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"pairs_{a.run}_{k}.pkl").write_bytes(pickle.dumps(out))
    print(f"{len(out)} of {len(todo[k::n])} pairs matched, {time.time() - t0:.0f} s", flush=True)


def solve_graph(P0: np.ndarray, edges: list, odo: list, fixed: int = 0, sigma: float = 0.02, odo_m: float = 0.03, odo_deg: float = 1.0) -> np.ndarray:
    """Poses (N, 4, 4) that place the matched points of every edge together (soft-L1), near the robot's own motion between
    consecutive frames. edges: (a, b, points in a, points in b)."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation as Ro
    n = len(P0)
    E = [(i, j, s[:12], d[:12]) for i, j, s, d in edges]
    ei, ej = (np.repeat([e[k] for e in E], [len(e[2]) for e in E]) for k in (0, 1))
    es, ed = np.concatenate([e[2] for e in E]), np.concatenate([e[3] for e in E])
    oi, oj = np.array(odo).T
    rel0 = np.linalg.inv(P0[oi]) @ P0[oj]

    def poses(x):
        x = x.reshape(n, 6)
        P = P0.copy()
        P[:, :3, :3] = Ro.from_rotvec(x[:, :3]).as_matrix() @ P0[:, :3, :3]
        P[:, :3, 3] += x[:, 3:]
        return P

    def f(x):
        P = poses(x)
        r = (np.einsum("nij,nj->ni", P[ei, :3, :3], es) + P[ei, :3, 3] - np.einsum("nij,nj->ni", P[ej, :3, :3], ed) - P[ej, :3, 3]) / sigma
        rel = np.linalg.inv(rel0) @ np.linalg.inv(P[oi]) @ P[oj]
        rot = Ro.from_matrix(rel[:, :3, :3]).as_rotvec() / np.radians(odo_deg)
        return np.concatenate([r.ravel(), (rel[:, :3, 3] / odo_m).ravel(), rot.ravel(), x[6 * fixed:6 * fixed + 6] * 1e4])
    m = 3 * len(ei) + 6 * len(oi) + 6
    J = lil_matrix((m, 6 * n), dtype=int)
    for k, (i, j) in enumerate(zip(ei, ej)):
        for q in (i, j):
            J[3 * k:3 * k + 3, 6 * q:6 * q + 6] = 1
    b = 3 * len(ei)
    for k, (i, j) in enumerate(zip(oi, oj)):
        for q in (i, j):
            J[b + 3 * k:b + 3 * k + 3, 6 * q:6 * q + 6] = 1
            J[b + 3 * len(oi) + 3 * k:b + 3 * len(oi) + 3 * k + 3, 6 * q:6 * q + 6] = 1
    J[m - 6:, 6 * fixed:6 * fixed + 6] = 1
    r = least_squares(f, np.zeros(6 * n), jac_sparsity=J.tocsr(), loss="soft_l1", max_nfev=40, x_scale="jac")
    return poses(r.x)


def solve(a) -> None:
    t0 = time.time()
    s, mem, new, final = load(a)
    pairs = [e for f in sorted(Path(a.out).glob(f"pairs_{a.run}_[0-9]*.pkl")) for e in pickle.loads(f.read_bytes())]
    test = np.random.default_rng(0).random(len(pairs)) < 0.2
    nm = len(mem.names)
    x = lambda e: (e["i"] + (nm if e["kind"][0] == "n" else 0), e["j"] + (nm if e["kind"] == "new-new" else 0), e["s"], e["d"])
    odo = [(i, i + 1) for i in range(nm - 1)] + [(nm + i, nm + i + 1) for i in range(len(new.names) - 1)]
    if a.raw_memory:            # the robot's own poses, when the run's memory had been aligned some other way
        mem.poses = np.stack([np.loadtxt(REPO / a.raw_memory / "poses" / f"{n}.txt").reshape(4, 4) for n in mem.names])
    P0 = np.concatenate([mem.poses, new.poses])
    train = [e for e, t in zip(pairs, test) if not t]
    P = solve_graph(P0, [x(e) for e in train], odo)
    keep = [e for e in train if e["kind"] != "memory-memory"]
    Q = solve_fixed(P0, keep, x, odo, nm)                      # the memory left as it is, only the new visit corrected
    # as a robot would: the memory from its own frames, put back on the map frame, then the visit against that
    from scripts.align_visit_poses import back_to_map_frame
    own = solve_graph(P0[:nm], [x(e) for e in train if e["kind"] == "memory-memory"], [o for o in odo if o[0] < nm - 1])
    S = solve_fixed(np.concatenate([np.stack(back_to_map_frame(list(own), list(mem.poses))), P0[nm:]]), keep, x, odo, nm)
    F = np.concatenate([mem.poses, final]) if len(final) == len(new.names) else None
    np.savez(Path(a.out) / f"poses_{a.run}.npz", joint=P, new_only=Q, sequential=S, robot=P0, n_memory=nm)
    if a.write:
        write_raw(a, mem, new, S, nm)
    print(f"{a.run}: {nm} memory + {len(new.names)} new frames, {len(pairs)} pairs, solved in {time.time() - t0:.0f} s")
    print("held-out pairs, error in cm (25/50/75/90 %)")
    for kind in KINDS:
        T = [e for e, t in zip(pairs, test) if t and e["kind"] == kind]
        if not T:
            print(f"  {kind}: none"); continue
        for name, A in (("robot", P0), ("run (ICP per frame)", F), ("new visit only", Q), ("memory, then visit", S), ("joint", P)):
            if A is None:
                continue
            v = [float(np.median(np.linalg.norm(place(A[i], p) - place(A[j], q), axis=1))) for i, j, p, q in map(x, T)]
            print(f"  {kind:14s} {name:20s} n={len(T):3d}  " + " / ".join(f"{100 * q:.1f}" for q in np.percentile(v, [25, 50, 75, 90])))
        print(f"  {kind:14s} {'floor (RANSAC fit)':20s}        {100 * np.median([e['residual'] for e in T]):.1f}")


def write_raw(a, mem, new, S, nm) -> None:
    """The corrected poses as raw recordings <memory>_pg and <new>_pg, with links to the pictures and depth."""
    import shutil
    for raw, V, P in ((a.raw_memory, mem, S[:nm]), (a.raw_new, new, S[nm:])):
        src, dst = REPO / raw, REPO / f"{raw}_pg"
        (dst / "poses").mkdir(parents=True, exist_ok=True)
        for sub in ("rgb", "depth"):
            if not (dst / sub).exists():
                (dst / sub).symlink_to((src / sub).resolve())
        shutil.copy(src / "camera.yaml", dst / "camera.yaml")
        names = sorted(f.stem for f in (src / "poses").glob("*.txt"))       # the raw recording has its own frame numbers
        assert len(names) == len(P), f"{src}: {len(names)} poses, {len(P)} frames"
        for old in (dst / "poses").glob("*.txt"):
            old.unlink()
        for n, q in zip(names, P):
            np.savetxt(dst / "poses" / f"{n}.txt", q)


def solve_fixed(P0, keep, x, odo, nm):
    """solve_graph with every memory frame fixed: memory points enter as world points of one fixed frame."""
    P1 = np.concatenate([np.eye(4)[None], P0[nm:]])
    E = []
    for e in keep:
        i, j, s, d = x(e)
        E.append((i - nm + 1, j - nm + 1, s, d) if j >= nm else (i - nm + 1, 0, s, place(P0[j], d)))
    R = solve_graph(P1, E, [(i - nm + 1, j - nm + 1) for i, j in odo if i >= nm])
    return np.concatenate([P0[:nm], R[1:]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True); p.add_argument("--new", required=True); p.add_argument("--out", required=True)
    p.add_argument("--measure", action="store_true"); p.add_argument("--solve", action="store_true")
    p.add_argument("--raw_memory"); p.add_argument("--raw_new"); p.add_argument("--write", action="store_true")
    p.add_argument("--per_frame", type=int, default=5); p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    if a.measure:
        measure(a)
    if a.solve:
        solve(a)

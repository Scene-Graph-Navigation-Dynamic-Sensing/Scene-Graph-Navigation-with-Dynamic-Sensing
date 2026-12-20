"""§8 decision, data association and identity.

  Chow's rule (eq. 19)   absent if P < C_D / C_FR (and the gated through coverage >= v_min),
                         present if P > 1 - C_D / C_MC, deferred otherwise
  explained              a new-video object at the same place as a memory object with the same look
                         (0.3 geometric + 0.7 cosine >= match_threshold) explains it. An absent object
                         explained this way is re-detected in place: present (P1, seeing is self-proving)
  association            absent objects x unexplained new-video objects: s_iu = 0.3 shape + 0.7 cosine,
                         shape = overlap once the two centroids coincide (a moved object is not at its
                         old place, so DovSG's place overlap would be 0). The Hungarian assignment
                         maximises sum s_iu x p(parent_u | i) (eq. 20); a pair is MOVED when s_iu >= delta
  group moves            a memory object whose support was matched as moved, and that was not matched
                         itself (deferred, or absent without a match), is offered the unexplained objects
                         that sit on the support's match in the new video or near its old place shifted by
                         the support's move: a pair with s_iu >= delta is MOVED with it (group_moved).
                         Without this a cup on a moved table that the old place did not show as absent
                         is re-detected on the table as a new object, a duplicate of the stale memory cup.
  leftovers              absent and unmatched -> REMOVED; unexplained new-video objects in space the
                         memory did not have occupied -> ADDED
"""
from __future__ import annotations

import numpy as np

import theory as T


def _embedding(obj) -> np.ndarray:
    ft = obj.get("semantic_embedding", obj.get("clip_ft"))
    ft = ft.detach().cpu().numpy() if hasattr(ft, "detach") else np.asarray(ft)
    ft = ft.astype(np.float32).ravel()
    return ft / max(np.linalg.norm(ft), 1e-8)


def identity_of(obs_object: dict, identity: dict, cos: np.ndarray) -> int | None:
    """tracking3d: index of the memory object whose 3D-tracker id this new object carries, or None. Only the
    memory's own ids (below identity["limit"]) count; several matching memory objects: the most alike. The pair
    also needs cosine >= identity["min_cosine"]."""
    ids = {int(t) for t in obs_object.get("track_ids") or [] if 0 <= int(t) < identity["limit"]}
    if not ids:
        return None
    cands = [i for i, s in enumerate(identity["mem"]) if s & ids and cos[i] >= identity.get("min_cosine", 0.0)]
    return max(cands, key=lambda i: cos[i]) if cands else None


def chow_labels(P: np.ndarray, coverage: np.ndarray, dcfg: dict) -> tuple[list, tuple]:
    lo, hi = T.chow_thresholds(dcfg["cost_false_removal"], dcfg["cost_missed_change"], dcfg["cost_defer"])
    labels = []
    for p, cov in zip(P, coverage):
        if p > hi:
            labels.append("present")
        elif p < lo and cov >= dcfg["v_min"]:
            labels.append("absent")
        else:
            labels.append("deferred")
    return labels, (lo, hi)


def shape_overlap(a: np.ndarray, b: np.ndarray, dist: float) -> float:
    """Share of b's points within dist of a's once both are centred: same shape and size."""
    from scipy.spatial import cKDTree

    d, _ = cKDTree(a - a.mean(0)).query(b - b.mean(0), k=1, distance_upper_bound=dist)
    return float(np.isfinite(d).mean())


class ExcludingTree:
    """Nearest-neighbour queries over a KD-tree's points minus some of them (`excluded`, a boolean mask), without
    building a new tree: a tree over a room's millions of memory voxels took 3.8 s to build (room_0, 6.6 M) at every
    update. Only query(pts, k=1, distance_upper_bound) is offered, with cKDTree's meaning (inf where no kept point is
    within the bound)."""

    def __init__(self, tree, excluded: np.ndarray, k: int = 16):
        self.tree, self.excluded, self.k = tree, np.asarray(excluded, bool), k

    def query(self, pts, k: int = 1, distance_upper_bound: float = np.inf):
        assert k == 1, "ExcludingTree answers k=1 only"
        pts = np.asarray(pts, np.float64)
        if not self.excluded.any():
            return self.tree.query(pts, k=1, distance_upper_bound=distance_upper_bound)
        n = self.tree.n
        kk = min(self.k, n)
        d, i = self.tree.query(pts, k=kk, distance_upper_bound=distance_upper_bound)
        d, i = d.reshape(len(pts), kk), i.reshape(len(pts), kk)
        found = np.isfinite(d)
        keep = found & ~self.excluded[np.minimum(i, n - 1)]
        best = np.where(keep, d, np.inf).min(axis=1)
        idx = np.where(keep.any(1), i[np.arange(len(pts)), np.argmax(keep, axis=1)], n)
        # all kk neighbours found and excluded: a kept point may lie further but still within the bound
        for r in np.flatnonzero(found.all(1) & ~keep.any(1)):
            cand = np.asarray(self.tree.query_ball_point(pts[r], distance_upper_bound), np.int64)
            cand = cand[~self.excluded[cand]]
            if cand.size:
                dd = np.linalg.norm(self.tree.data[cand] - pts[r], axis=1)
                best[r], idx[r] = dd.min(), cand[int(np.argmin(dd))]
        return best, idx


def associate(memory_objects, mem_obj_pts, labels, obs_objects, obs_pts, obs_parent_obs, root_id, receptacles_of,
              n_receptacles, remaining_tree, dcfg, mem_parent: dict | None = None, weak: list | None = None,
              near: list | None = None, identity: dict | None = None) -> dict:
    """obs_parent_obs[u]: id (in the new video's graph) of what new-video object u stands on / is in, or None.
    It becomes a memory id through the "explains" matches (the root, the floor, keeps its id).
    receptacles_of[i]: memory object i's receptacle counts.
    mem_parent ({memory id: its support's memory id}) turns on the group moves.
    weak: memory objects not absent whose old place the evidence barely covers (not committed present). They may
    be matched as moved too, at s >= delta_weak: room_0's moved chair was "present" (P 0.92) from 11 % of its
    voxels, so its new place was added as a second chair.
    near: memory objects judged present from less than half their voxels. Moved a short way, an object hides its
    old place from the side the robot looks from, and its own voxels next to the old place read as "present"
    (room_0's chair, 0.8 m: committed present from 30 % of its voxels). Such an object is matched as moved
    (s >= delta_weak) only to a new object within near_margin_m of its old box.
    identity (tracking3d, see identity_of): {"mem": [set of 3D-tracker ids per memory object], "limit": ids below
    it are the memory's, "min_cosine": float}. A new object the tracker gave a memory object's id is that object:
    explained by it where it touches it, else moved to it (both still need min_cosine of embedding agreement).
    Returns rows per new-video object and the moved pairs."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree

    trees = [cKDTree(p) for p in mem_obj_pts]
    mem_emb = np.stack([_embedding(o) for o in memory_objects])
    rows, explained_by = [], {}
    ident_moved: dict[int, int] = {}            # memory index -> new object index, moved by the 3D tracker's identity
    for u, (o, pts) in enumerate(zip(obs_objects, obs_pts)):
        cos = mem_emb @ _embedding(o)
        geo = np.array([np.isfinite(t.query(pts, k=1, distance_upper_bound=dcfg["match_distance_m"])[0]).mean()
                        for t in trees])
        score = 0.3 * geo + 0.7 * cos
        score_geo = np.where(geo >= dcfg["min_geometric"], score, -1)
        j = int(np.argmax(score_geo))
        d, _ = remaining_tree.query(pts, k=1, distance_upper_bound=dcfg["novelty_distance_m"])
        novelty = float(np.isinf(d).mean())
        row = {"index": u, "object": o["class_id"], "voxels": int(len(pts)), "detections": int(o["num_detections"]),
               "centroid": np.round(pts.mean(0), 3).tolist(), "novelty": round(novelty, 3),
               "best_memory": memory_objects[j]["class_id"], "cosine": round(float(cos[j]), 3),
               "geometric": round(float(geo[j]), 3), "score": round(float(score[j]), 3)}
        i3 = identity_of(o, identity, cos) if identity else None
        if i3 is not None:
            row["identity"] = memory_objects[i3]["class_id"]
            if geo[i3] >= dcfg["min_geometric"]:
                j = i3                          # where it was: it explains its own memory object
                row.update(best_memory=memory_objects[j]["class_id"], cosine=round(float(cos[j]), 3),
                           geometric=round(float(geo[j]), 3), score=round(float(score[j]), 3))
                row["decision"] = "explains"
                row["memory_id"] = memory_objects[j]["class_id"]
                explained_by.setdefault(j, []).append(u)
                rows.append(row)
                continue
            if novelty >= dcfg["min_novelty"] and i3 not in ident_moved:
                row["decision"] = "unexplained"    # moved: assigned below, before the Hungarian matching
                ident_moved[i3] = u
                rows.append(row)
                continue
        # or: touching it (geo >= min_geometric) and looking just like it. room_0's stool, re-detected 0.26 m off
        # (geo 0.21, cosine 0.885, score 0.68), was added as a second stool
        if score_geo[j] >= dcfg["match_threshold"] or (score_geo[j] >= 0 and cos[j] >= dcfg.get("explain_cosine", 2.0)):
            row["decision"] = "explains"
            row["memory_id"] = memory_objects[j]["class_id"]
            explained_by.setdefault(j, []).append(u)
        elif novelty >= dcfg["min_novelty"]:
            row["decision"] = "unexplained"
        else:
            row["decision"] = "in the memory map already"
            row["inside"] = memory_objects[int(np.argmax(geo))]["class_id"] if geo.max() > 0 else "background"
        rows.append(row)

    obs_to_mem = {r["object"]: r["memory_id"] for r in rows if r["decision"] == "explains"}
    obs_parent = [obs_to_mem.get(p, root_id if p == root_id else None) for p in obs_parent_obs]
    for r in rows:
        r["parent"] = obs_parent[r["index"]]
    redetected = [memory_objects[i]["class_id"] for i in explained_by if labels[i] == "absent"]
    if dcfg["redetection_overrides_absent"]:
        for i in explained_by:
            if labels[i] == "absent":
                labels[i] = "present"
    absent = [i for i, lab in enumerate(labels) if lab == "absent"]
    n_absent = len(absent)
    absent += [i for i in (weak or []) if labels[i] != "absent" and i not in explained_by]
    n_weak = len(absent)
    absent += [i for i in (near or []) if i not in absent and labels[i] != "absent" and i not in explained_by]
    unexplained = [r["index"] for r in rows if r["decision"] == "unexplained"]

    def beside(i, u):
        g = dcfg.get("near_margin_m", 0.5)
        c = obs_pts[u].mean(0)
        return bool(np.all(c[:2] >= mem_obj_pts[i][:, :2].min(0) - g) and np.all(c[:2] <= mem_obj_pts[i][:, :2].max(0) + g))
    moved, pair_scores = {}, []
    # the 3D tracker's identity: a memory object it found at a new place moved there (unless something re-detected
    # it at its old place, then the identity is not trusted)
    for i, u in ident_moved.items():
        if i in explained_by:
            rows[u]["identity_ignored"] = "the memory object was re-detected in place"
            continue
        moved[i] = u
        rows[u]["moved_by"] = "identity"
    if moved:
        keep = [k for k, i in enumerate(absent) if i not in moved]
        n_absent, n_weak = sum(k < n_absent for k in keep), sum(k < n_weak for k in keep)
        absent = [absent[k] for k in keep]
        unexplained = [u for u in unexplained if u not in moved.values()]
    if absent and unexplained:
        s = np.zeros((len(absent), len(unexplained)))
        weighted = np.zeros_like(s)
        for a, i in enumerate(absent):
            for b, u in enumerate(unexplained):
                cos = float(mem_emb[i] @ _embedding(obs_objects[u]))
                shp = shape_overlap(mem_obj_pts[i], obs_pts[u], dcfg["shape_distance_m"])
                s[a, b] = 0.3 * shp + 0.7 * cos if a < n_weak or beside(i, u) else 0.0
                prior = T.receptacle_prior(receptacles_of[i], obs_parent[u] or "none", n_receptacles, dcfg["beta"])
                weighted[a, b] = s[a, b] * prior
                pair_scores.append({"memory": memory_objects[i]["class_id"], "new": obs_objects[u]["class_id"],
                                    "cosine": round(cos, 3), "shape": round(shp, 3), "s": round(float(s[a, b]), 3),
                                    "receptacle_prior": round(prior, 3), "new_parent": obs_parent[u]})
        # a pair under its threshold is no move: left in, it could win the assignment and then be dropped, taking
        # a real move's object with it. room_0 C1 (rt_unseen_20261220): carpet_1 -> the moved pot (s 0.565, prior
        # 0.154) outweighed vase_1 -> the pot (s 0.86, prior 0.077); the pair was dropped, and the pot was added
        # as a new footstool while vase_1 was removed
        need = np.array([dcfg["delta"] if a < n_absent else dcfg.get("delta_weak", dcfg["delta"])
                         for a in range(len(absent))])[:, None]
        weighted = np.where(s >= need, weighted, 0.0)
        ra, cb = linear_sum_assignment(-weighted)
        for a, b in zip(ra, cb):
            if s[a, b] >= (dcfg["delta"] if a < n_absent else dcfg.get("delta_weak", dcfg["delta"])):
                moved[absent[a]] = unexplained[b]
    duplicates = _same_name_duplicates(memory_objects, mem_obj_pts, labels, obs_objects, obs_pts, rows, moved,
                                       mem_emb, set(weak or []) | set(near or []), dcfg)
    group_moved = _group_moves(memory_objects, mem_obj_pts, labels, obs_objects, obs_pts, obs_parent_obs, rows,
                               moved, mem_emb, mem_parent, dcfg) if mem_parent else []
    for i, u in moved.items():
        rows[u]["decision"] = "moved"
        rows[u]["memory_id"] = memory_objects[i]["class_id"]
    for r in rows:
        if r["decision"] == "unexplained":
            r["decision"] = "added"
    for u, cid in duplicates.items():
        rows[u]["decision"] = "duplicate"
        rows[u]["memory_id"] = cid
    final = {}
    for i, lab in enumerate(labels):
        cid = memory_objects[i]["class_id"]
        if i in moved:
            final[cid] = "moved"
        else:
            final[cid] = "removed" if lab == "absent" else lab
    return {"rows": rows, "moved": {memory_objects[i]["class_id"]: u for i, u in moved.items()},
            "labels": final, "redetected_in_place": redetected, "pair_scores": pair_scores,
            "group_moved": group_moved, "duplicates": duplicates}


def _same_name_duplicates(memory_objects, mem_obj_pts, labels, obs_objects, obs_pts, rows, moved, mem_emb,
                          barely_seen: set, dcfg) -> dict:
    """A new object left unexplained that has the name of a memory object still in the map, lies within
    duplicate_margin_m of its box and looks like it (cosine >= duplicate_cosine) is that object, not a second one.
    room_0 chain C, 2026-12-19: a search moved the gold vase's voxels to where it was found, 0.16 m off the vase.
    The next update saw the vase beside them (no overlap; pair s 0.750 against delta_weak 0.752) and added it as
    vase_3, and the next search rejected the vase as more like vase_3 than vase_0.
    A barely seen memory object (weak / near) is matched as moved (added to `moved` in place): its voxels are
    stale. Any other is kept, and the new object is dropped as a duplicate. Returns {new index: memory id} of the
    dropped ones."""
    margin = dcfg.get("duplicate_margin_m", 0.3)
    min_cos = dcfg.get("duplicate_cosine", 2.0)
    taken = set(moved.values())
    out = {}
    for r in rows:
        u = r["index"]
        if r["decision"] != "unexplained" or u in taken:
            continue
        name = str(obs_objects[u].get("class_name", "")).strip().lower()
        c = obs_pts[u].mean(0)
        e = _embedding(obs_objects[u])
        best = None
        for i, o in enumerate(memory_objects):
            if labels[i] == "absent" or i in moved or len(mem_obj_pts[i]) == 0:
                continue
            if str(o.get("class_name", "")).strip().lower() != name:
                continue
            lo, hi = mem_obj_pts[i][:, :2].min(0) - margin, mem_obj_pts[i][:, :2].max(0) + margin
            if not (np.all(c[:2] >= lo) and np.all(c[:2] <= hi)):
                continue
            cos = float(mem_emb[i] @ e)
            if cos >= min_cos and (best is None or cos > best[0]):
                best = (cos, i)
        if best is None:
            continue
        cos, i = best
        r["duplicate_of"] = memory_objects[i]["class_id"]
        r["duplicate_cosine"] = round(cos, 3)
        if i in barely_seen:
            moved[i] = u
            taken.add(u)
        else:
            out[u] = memory_objects[i]["class_id"]
    return out


def _group_moves(memory_objects, mem_obj_pts, labels, obs_objects, obs_pts, obs_parent_obs, rows, moved,
                 mem_emb, mem_parent, dcfg) -> list[dict]:
    """Adds to `moved` (in place) the objects that moved with a moved support (see the module docstring).
    Breadth first, so a cup on a tray on a moved table follows the tray once the tray is matched."""
    idx = {o["class_id"]: i for i, o in enumerate(memory_objects)}
    children: dict[int, list[int]] = {}
    for cid, parent in mem_parent.items():
        if cid in idx and parent in idx:
            children.setdefault(idx[parent], []).append(idx[cid])
    taken = set(moved.values())
    max_dist = dcfg.get("group_move_distance_m", 0.3)
    out, queue = [], list(moved)
    while queue:
        si = queue.pop(0)
        su = moved[si]
        shift = obs_pts[su].mean(0) - mem_obj_pts[si].mean(0)
        for ci in children.get(si, []):
            if ci in moved or labels[ci] not in ("deferred", "absent") or len(mem_obj_pts[ci]) == 0:
                continue
            expected = mem_obj_pts[ci].mean(0) + shift
            best = None
            for r in rows:
                u = r["index"]
                if r["decision"] != "unexplained" or u in taken:
                    continue
                on_it = obs_parent_obs[u] is not None and obs_parent_obs[u] == obs_objects[su]["class_id"]
                dist = float(np.linalg.norm(obs_pts[u].mean(0) - expected))
                if not (on_it or dist <= max_dist):
                    continue
                cos = float(mem_emb[ci] @ _embedding(obs_objects[u]))
                s = 0.3 * shape_overlap(mem_obj_pts[ci], obs_pts[u], dcfg["shape_distance_m"]) + 0.7 * cos
                if s >= dcfg["delta"] and (best is None or s > best[0]):
                    best = (s, u, on_it, dist)
            if best is not None:
                s, u, on_it, dist = best
                moved[ci] = u
                taken.add(u)
                queue.append(ci)
                out.append({"memory": memory_objects[ci]["class_id"], "new": obs_objects[u]["class_id"],
                            "with": memory_objects[si]["class_id"], "s": round(s, 3), "on_support": on_it,
                            "distance_m": round(dist, 3), "was": labels[ci]})
    return out

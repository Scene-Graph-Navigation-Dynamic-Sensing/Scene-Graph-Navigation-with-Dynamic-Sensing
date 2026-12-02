"""In-session change detection on a ray-cast scene (no GPU, no models).

A floor 50 cm below the camera (y = 0.5, camera y points down), a far wall, a 20 cm box on the floor. The camera looks at the box
(frames 0-11), turns round (12-29), and looks back (30-49). Fusion is a stand-in: the box's object is
committed at frame 12; a second object is committed where the detector would see the box at its new place.

    python -m pytest dynamic_updates/in_session/test_in_session.py -q
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from monitor import SessionChangeMonitor  # noqa: E402

W, H, FOCAL = 200, 160, 150.0
K = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1.0]])
FLOOR_Y, WALL_Z, BACK_WALL_Z = 0.5, 3.0, -2.5
OLD, NEW = np.array([-0.3, 0.4, 1.5]), np.array([0.35, 0.4, 1.5])
PUSHED = OLD + np.array([0.08, 0.0, 0.0])  # a small push: fusion merges the new view into the old object
HALF = 0.1
FLOOR_RGB, WALL_RGB = (0.45, 0.45, 0.45), (0.6, 0.6, 0.7)


class FakeVD:
    lower, res, n = np.array([-4.0, -4.0, -4.0]), 0.01, 800

    def point_to_index(self, p):
        v = np.floor((p - self.lower) / self.res).astype(np.int64)
        return v[..., 0] * self.n * self.n + v[..., 1] * self.n + v[..., 2]

    def index_to_point(self, idx):
        idx = np.asarray(idx, np.int64)
        v = np.stack([idx // (self.n * self.n), (idx // self.n) % self.n, idx % self.n], -1)
        return self.lower + (v + 0.5) * self.res


class FakeFusion:
    """The parts of InstanceFusion the monitor touches; merge is DoVSG's rule (lists add, embeddings average)."""

    def __init__(self):
        self.objects, self._lock, self._pending = [], threading.RLock(), {}

    def merge_obj_to_obj(self, o1, o2, run_dbscan=False):
        n1, n2 = o1["num_detections"], o2["num_detections"]
        for k in o1:
            if k in ("clip_ft", "class_name", "class_id"):
                continue
            o1[k] += o2[k]
        o1["indexes"] = list(np.unique(o1["indexes"]))
        e = o1["clip_ft"] * n1 + o2["clip_ft"] * n2
        o1["clip_ft"] = e / np.linalg.norm(e)
        return o1


def pose(yaw_deg: float) -> np.ndarray:
    a = np.deg2rad(yaw_deg)
    P = np.eye(4)
    P[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    return P


def render(P, boxes):
    """boxes: [(centre, half, rgb, id)]. Returns depth, rgb, id map (-1 background) and camera-frame points."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(u - K[0, 2]) / FOCAL, (v - K[1, 2]) / FOCAL, np.ones_like(u, float)], -1)
    d = d_cam @ P[:3, :3].T
    o = P[:3, 3]
    t = np.full((H, W), np.inf)
    rgb = np.zeros((H, W, 3))
    ids = np.full((H, W), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for tp, colour in (((FLOOR_Y - o[1]) / d[..., 1], FLOOR_RGB), ((WALL_Z - o[2]) / d[..., 2], WALL_RGB),
                           ((BACK_WALL_Z - o[2]) / d[..., 2], WALL_RGB)):
            ok = (tp > 0) & (tp < t)
            t[ok], rgb[ok] = tp[ok], colour
        for centre, half, colour, oid in boxes:
            lo, hi = (centre - half - o) / d, (centre + half - o) / d
            tmin = np.nanmax(np.minimum(lo, hi), -1)
            tmax = np.nanmin(np.maximum(lo, hi), -1)
            ok = (tmax >= tmin) & (tmin > 0) & (tmin < t)
            t[ok], rgb[ok], ids[ok] = tmin[ok], colour, oid
    valid = np.isfinite(t) & (t < 8)
    depth = np.where(valid, t, 0.0)
    return depth, rgb, ids, d_cam * depth[..., None], valid


def make_frame(vd, P, boxes):
    depth, rgb, ids, pc, valid = render(P, boxes)
    world = pc @ P[:3, :3].T + P[:3, 3]
    pix = np.where(valid, vd.point_to_index(world), -1)
    frame = {"rgb": rgb, "depth": depth, "valid": valid, "pose": P, "intrinsic": K}
    return frame, pix, valid, ids


def obj_dict(vd, frames_ids, oid, emb, first):
    idx = np.unique(np.concatenate([pix[ids == oid] for pix, ids in frames_ids]))
    return {"indexes": list(idx), "clip_ft": emb / np.linalg.norm(emb), "num_detections": len(frames_ids),
            "image_name": [f"{first + i:06d}" for i in range(len(frames_ids))], "track_names": [],
            "class_name": "object", "class_id": "object", "mask_idx": [], "track_ids": []}


RED = (0.8, 0.1, 0.1)


def run(scenario: str, new_seen_at: int = 42, new_emb=None, cfg=None):
    """scenario: moved | removed | static | occluded | pushed. Returns (monitor, fusion, the box's dict, the new
    dict)."""
    rng = np.random.default_rng(1)
    vd, fusion = FakeVD(), FakeFusion()
    mon = SessionChangeMonitor({"frame_dt_s": 0.1, "evidence_frame_stride": 1, **(cfg or {})})
    mon.start(fusion, vd)
    emb = rng.normal(size=64)
    seen_old, seen_new = [], []
    box = obj = new = None
    for f in range(50):
        if f < 12:
            P, boxes = pose(0), [(OLD, HALF, RED, 1)]
        elif f < 30:
            P, boxes = pose(180), [(OLD, HALF, RED, 1)]
        else:
            P = pose(0)
            boxes = {"moved": [(NEW, HALF, RED, 2)], "removed": [], "static": [(OLD, HALF, RED, 1)],
                     "occluded": [(OLD, HALF, RED, 1), (np.array([-0.3, 0.35, 0.9]), 0.2, (0.1, 0.5, 0.1), 9)],
                     "pushed": [(PUSHED, HALF, RED, 1)]}[scenario]
        frame, pix, valid, ids = make_frame(vd, P, boxes)
        if f < 12:
            seen_old.append((pix, ids))
        if f >= 30 and scenario in ("moved", "pushed"):
            seen_new.append((pix, ids))
        if f == 12:  # the box's track ended: fusion commits it
            box = obj_dict(vd, seen_old, 1, emb, 0)
            fusion.objects.append(box)
        if scenario == "moved" and f == new_seen_at:
            e = emb + 0.15 * rng.normal(size=64) if new_emb is None else new_emb
            new = obj_dict(vd, seen_new[:10], 2, e, 30)
            fusion.objects.append(new)
        if scenario == "pushed" and f == 42:  # the new track overlaps the old object: fusion merges it in
            fusion.merge_obj_to_obj(box, obj_dict(vd, seen_new[:10], 1, emb, 30))
        mon.on_frame(f, pix, valid, frame)
    mon.finish(50)
    return mon, fusion, box, new


def kinds(mon):
    return [e["event"] for e in mon.events]


def test_moved_object_keeps_its_identity():
    mon, fusion, box, new = run("moved")
    assert "absent" in kinds(mon) and "moved" in kinds(mon)
    assert "removed" not in kinds(mon)
    assert len(fusion.objects) == 1 and fusion.objects[0] is box          # the old node, at its new place
    centre = FakeVD().index_to_point(fusion.objects[0]["indexes"]).mean(0)
    assert abs(centre[0] - NEW[0]) < 0.05
    moved = next(e for e in mon.events if e["event"] == "moved")
    assert moved["distance_m"] > 0.5 and moved["cosine"] > 0.9
    stale = mon.stale_free_voxels()
    assert len(stale) > 100 and abs(FakeVD().index_to_point(stale).mean(0)[0] - OLD[0]) < 0.05


def test_moved_seen_at_new_place_before_the_old_place_is_judged():
    mon, fusion, box, _ = run("moved", new_seen_at=31)  # second object committed before the old one is judged
    assert kinds(mon).count("moved") == 1
    assert len(fusion.objects) == 1 and fusion.objects[0] is box


def test_removed_when_nothing_explains_it():
    mon, fusion, _, _ = run("removed")
    assert kinds(mon) == ["absent", "removed"]
    assert fusion.objects == []


def test_a_different_object_is_not_a_move():
    mon, fusion, box, new = run("moved", new_emb=np.random.default_rng(7).normal(size=64))
    assert "moved" not in kinds(mon) and "removed" in kinds(mon)
    assert len(fusion.objects) == 1 and fusion.objects[0] is new


def revisit(mon):
    """(frame, P, rho, coverage) of the box's looks after the camera turned back."""
    return [x for x in next(iter(mon.states.values())).trajectory if x[0] >= 30]


def test_gate_is_active_on_revisit():
    """The background around the box vouches for the view, so absence evidence would count (rho > 0.5)."""
    mon, _, _, _ = run("static")
    assert len(revisit(mon)) >= 15 and min(r[2] for r in revisit(mon)) > 0.5


def test_static_revisit_changes_nothing():
    mon, fusion, box, _ = run("static")
    assert kinds(mon) == []
    assert fusion.objects == [box]
    s = next(iter(mon.states.values()))
    assert s.P > 0.99 and s.carved == 0


def test_occluded_is_not_absent():
    """Something in front of the box: its voxels are occluded (no evidence at all), not seen through."""
    mon, fusion, box, _ = run("occluded")
    assert kinds(mon) == [] and fusion.objects == [box]
    assert revisit(mon) == []


def test_carving_is_off_by_default():
    mon, fusion, box, _ = run("pushed")
    assert "carved" not in kinds(mon) and next(iter(mon.states.values())).carved == 0


def test_small_push_is_carved_not_smeared():
    mon, fusion, box, _ = run("pushed", cfg={"carve": True})
    assert "absent" not in kinds(mon) and "carved" in kinds(mon)
    assert fusion.objects == [box]
    pts = FakeVD().index_to_point(box["indexes"])
    assert abs(pts.mean(0)[0] - PUSHED[0]) < 0.03       # centred on where the box is now
    strip = pts[:, 0] < OLD[0] - HALF + 0.04            # the 8 cm strip the box left
    # gone, except the row touching the floor: within the depth tolerance it is the floor (carving is depth-only)
    assert not (strip & (pts[:, 1] < FLOOR_Y - 0.06)).any() and strip.mean() < 0.05


def test_no_gate_support_no_removal():
    """Without background or neighbours to vouch for the view, absence evidence counts for nothing (§7)."""
    mon, fusion, box, _ = run("removed", cfg={"background_weight": 0.0})
    assert "absent" not in kinds(mon) and fusion.objects == [box]


def test_dynamism_export_learns_the_move(tmp_path):
    class Node:
        def __init__(self, node_id, children=()):
            self.node_id, self.node_class, self.parent_relation, self.is_part = node_id, node_id, "on", False
            self.children = {c.node_id: c for c in children}

    class Graph:
        def __init__(self, root):
            self.root = root

    mon, fusion, box, _ = run("moved")
    final = [{**box, "class_id": "mug_0", "class_name": "mug"}]
    state = mon.export_dynamism(final, Graph(Node("floor", [Node("mug_0")])), tmp_path / "d.json", "s")
    rec = state["objects"]["mug_0"]
    assert [h["outcome"] for h in rec["history"]] == ["moved", "present"]
    assert rec["history"][0]["rate_after"] > rec["history"][0]["rate_before"]
    assert (tmp_path / "d.json").exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

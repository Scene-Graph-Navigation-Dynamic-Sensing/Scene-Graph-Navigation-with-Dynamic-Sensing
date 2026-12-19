"""decide._same_name_duplicates: a re-seen object beside its own memory voxels is not added a second time."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
import decide as D  # noqa: E402

CFG = {"duplicate_margin_m": 0.3, "duplicate_cosine": 0.75}


def _box(cx, cy, n=200, size=0.2, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([cx + rng.uniform(-size / 2, size / 2, n), cy + rng.uniform(-size / 2, size / 2, n),
                            rng.uniform(0.0, 0.3, n)])


def _obj(cid, name, emb):
    return {"class_id": cid, "class_name": name, "semantic_embedding": np.asarray(emb, dtype=np.float32)}


def _case(obs_name="vase", obs_xy=(2.28, 0.06), obs_emb=(0.78, 0.63, 0.0), label="present"):
    memory = [_obj("vase_0", "vase", [1, 0, 0]), _obj("pillow_0", "pillow", [0, 0, 1])]
    mem_pts = [_box(2.12, -0.01), _box(5.0, 5.0, seed=1)]
    obs = [_obj("j2:vase_0", obs_name, obs_emb)]
    rows = [{"index": 0, "decision": "unexplained"}]
    mem_emb = np.stack([D._embedding(o) for o in memory])
    return memory, mem_pts, [label, "present"], obs, [_box(*obs_xy, seed=2)], rows, mem_emb


def test_barely_seen_memory_object_is_matched_as_moved():
    memory, mem_pts, labels, obs, obs_pts, rows, mem_emb = _case()
    moved = {}
    out = D._same_name_duplicates(memory, mem_pts, labels, obs, obs_pts, rows, moved, mem_emb, {0}, CFG)
    assert moved == {0: 0} and out == {}
    assert rows[0]["duplicate_of"] == "vase_0"


def test_well_seen_memory_object_drops_the_new_one():
    memory, mem_pts, labels, obs, obs_pts, rows, mem_emb = _case()
    moved = {}
    out = D._same_name_duplicates(memory, mem_pts, labels, obs, obs_pts, rows, moved, mem_emb, set(), CFG)
    assert moved == {} and out == {0: "vase_0"}


def test_other_name_far_away_or_unlike_is_still_added():
    for kw in ({"obs_name": "bowl"}, {"obs_xy": (3.0, 1.0)}, {"obs_emb": (0.2, 0.98, 0.0)}, {"label": "absent"}):
        memory, mem_pts, labels, obs, obs_pts, rows, mem_emb = _case(**kw)
        moved = {}
        out = D._same_name_duplicates(memory, mem_pts, labels, obs, obs_pts, rows, moved, mem_emb, {0}, CFG)
        assert moved == {} and out == {}, kw


def test_off_without_duplicate_cosine():
    memory, mem_pts, labels, obs, obs_pts, rows, mem_emb = _case()
    moved = {}
    out = D._same_name_duplicates(memory, mem_pts, labels, obs, obs_pts, rows, moved, mem_emb, {0}, {})
    assert moved == {} and out == {}

"""Recognition-free change hypotheses (dynamic_updates/covis_gate/hypotheses.py): anonymous objects come from the
background minus floor and walls, sit on the right support, and new geometry no detection explains is kept."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"))
H = pytest.importorskip("hypotheses")

RES = 0.01


def box(lo, hi, res=RES, shell=True):
    """Voxel centres of a box surface (shell) or solid, metres."""
    axes = [np.arange(a, b + 1e-9, res) for a, b in zip(lo, hi)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    if not shell:
        return g
    lo, hi = np.asarray(lo), np.asarray(hi)
    on = np.any(np.isclose(g, lo, atol=res / 2) | np.isclose(g, hi, atol=res / 2), axis=1)
    return g[on]


@pytest.fixture
def room():
    floor = box((0, 0, 0), (3, 3, 0.0), res=0.02, shell=False)
    wall = box((0, 0, 0), (0.0, 3, 2.5), res=0.02, shell=False)
    table = box((1.5, 1.5, 0.0), (2.1, 2.1, 0.75), res=0.02)                 # named object 0
    crate = box((0.6, 2.0, 0.0), (0.9, 2.3, 0.3), res=0.02)                  # unnamed, on the floor
    cup = box((1.8, 1.8, 0.76), (1.88, 1.88, 0.86), res=0.01)                # unnamed, on the table
    pts = np.concatenate([floor, wall, table, crate, cup])
    owner = np.full(len(pts), -1)
    a = len(floor) + len(wall)
    owner[a:a + len(table)] = 0
    return {"pts": pts, "owner": owner, "table": table, "crate_c": crate.mean(0), "cup_c": cup.mean(0)}


def cfg(**kw):
    c = dict(H.DEFAULTS)
    c.update(kw)
    return c


def test_clutter_finds_unnamed_things_not_structure(room):
    cl = H.clutter_clusters(room["pts"], room["owner"], cfg())
    cents = np.array([h["centroid"] for h in cl])
    assert len(cl) == 2, [h["extent"] for h in cl]
    for want in (room["crate_c"], room["cup_c"]):
        assert np.min(np.linalg.norm(cents - want, axis=1)) < 0.05
    assert all(h["id"].startswith("unknown_") for h in cl)
    # named voxels are never part of an anonymous object
    rows = np.concatenate([h["rows"] for h in cl])
    assert (room["owner"][rows] == -1).all()


def test_support_of_cup_is_the_table_and_crate_is_on_the_floor(room):
    cl = H.clutter_clusters(room["pts"], room["owner"], cfg())
    by = {("cup" if h["extent"].max() < 0.2 else "crate"): h for h in cl}
    objs = {"table_0": room["table"]}
    assert H.support_of(by["cup"]["centroid"], by["cup"]["extent"], by["cup"]["bottom_z"], objs, cfg()) == "table_0"
    assert H.support_of(by["crate"]["centroid"], by["crate"]["extent"], by["crate"]["bottom_z"], objs, cfg()) == "floor_0"


def test_size_limits_drop_specks_and_huge_blobs(room):
    speck = np.array([[2.5, 0.5, 1.0]])
    pts = np.concatenate([room["pts"], speck])
    owner = np.concatenate([room["owner"], [-1]])
    assert len(H.clutter_clusters(pts, owner, cfg())) == 2
    small = cfg(hyp_max_extent_m=0.2, hyp_split_depth=0)                 # no splitting: too big is dropped
    assert len(H.clutter_clusters(room["pts"], room["owner"], small)) == 1   # only the cup


def test_anonymous_owner_codes(room):
    cl = H.clutter_clusters(room["pts"], room["owner"], cfg())
    own = H.anonymous_owner(len(room["pts"]), room["owner"], cl)
    assert set(np.unique(own)) <= {-2, -1, 0, 1}
    assert (own[room["owner"] == 0] == -2).all()
    for k, h in enumerate(cl):
        assert (own[h["rows"]] == k).all()


def test_unexplained_regions_keep_only_what_no_detection_covers():
    a = box((1, 1, 0.8), (1.1, 1.1, 0.9))
    b = box((2, 2, 0.8), (2.1, 2.1, 0.9))
    regions = [{"voxels": len(a), "frames_seeing": 5}, {"voxels": len(b), "frames_seeing": 4}]
    out = H.unexplained_regions([a, b], regions, [a + 0.01], cfg())     # a detection covers region a only
    assert len(out) == 1 and np.allclose(out[0]["centroid"], b.mean(0))
    assert len(H.unexplained_regions([a, b], regions, [], cfg())) == 2   # no detections at all


def test_presence_from_support_monotone():
    p = [H.presence_from_support(f, 3) for f in (0, 3, 6, 30)]
    assert p[0] == 0.5 and p[1] == pytest.approx(0.6) and p[1] < p[2] < p[3] <= 0.95


def test_to_json_rounds_and_sizes():
    j = H.to_json({"id": "unknown_1", "centroid": [1.23456, 2, 3], "extent": [0.1, 0.25, 0.05]}, "vanished", P=0.123456)
    assert j == {"id": "unknown_1", "kind": "vanished", "centroid": [1.235, 2.0, 3.0], "extent": [0.1, 0.25, 0.05],
                 "size_m": 0.25, "P": 0.1235}


def test_things_on_an_unnamed_shelf_are_split_from_it(room):
    """Books on a shelf the detector did not name: the shelf + books group is too big, its boards are planes."""
    boards = np.concatenate([box((2.6, 0.4, z), (2.9, 2.4, z), res=0.02, shell=False) for z in (0.0, 0.6, 1.2, 1.8)])
    sides = np.concatenate([box((2.6, y, 0.0), (2.9, y, 1.8), res=0.02, shell=False) for y in (0.4, 2.4)])
    books = [box((2.65, y, 0.62), (2.85, y + 0.06, 0.86), res=0.01) for y in (0.8, 1.4, 2.0)]
    pts = np.concatenate([room["pts"], boards, sides] + books)
    owner = np.concatenate([room["owner"], np.full(len(pts) - len(room["pts"]), -1)])
    cl = H.clutter_clusters(pts, owner, cfg())
    cents = np.array([h["centroid"] for h in cl])
    for b in books:
        assert np.min(np.linalg.norm(cents - b.mean(0), axis=1)) < 0.06, b.mean(0)


def test_trim_on_a_wall_is_not_a_thing(room):
    trim = box((0.02, 0.5, 0.05), (0.04, 1.5, 0.12), res=0.01, shell=False)       # skirting board on the x = 0 wall
    pts = np.concatenate([room["pts"], trim])
    owner = np.concatenate([room["owner"], np.full(len(trim), -1)])
    cl = H.clutter_clusters(pts, owner, cfg())
    assert len(cl) == 2 and all(np.linalg.norm(h["centroid"] - trim.mean(0)) > 0.2 for h in cl)


def _view(depth_value, K, shape=(48, 64)):
    """A camera at the origin looking down +z (OpenCV), seeing a flat wall at depth_value."""
    return np.eye(4), np.full(shape, depth_value), np.ones(shape, bool)


def test_seen_free_share_needs_the_memory_to_have_seen_through():
    K = np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]])
    region = np.array([[0.0, 0.0, 2.0], [0.1, 0.0, 2.0]])
    assert H.seen_free_share([region], [_view(4.0, K)], K, 0.1) == [1.0]      # wall at 4 m: seen through at 2 m
    assert H.seen_free_share([region], [_view(1.5, K)], K, 0.1) == [0.0]      # something in front: never seen
    assert H.seen_free_share([region], [_view(2.05, K)], K, 0.1) == [0.0]     # surface right there: not free
    behind = region * [1, 1, -1]                                                # behind the camera: not in view
    assert H.seen_free_share([region, behind], [_view(4.0, K)], K, 0.1) == [1.0, 0.0]


def test_unexplained_regions_keep_their_points():
    a = box((1, 1, 0.8), (1.1, 1.1, 0.9))
    out = H.unexplained_regions([a], [{"voxels": len(a), "frames_seeing": 5}], [], cfg())
    assert out[0]["points"] is a


def test_vanished_regions_find_a_small_thing_gone_from_a_present_group():
    shelf = box((0, 0, 0.5), (1.0, 0.3, 0.52), res=0.01, shell=False)
    cup = box((0.4, 0.1, 0.53), (0.48, 0.18, 0.63), res=0.01)
    pts = np.concatenate([shelf, cup])
    owner = np.full(len(pts), -1)
    totals = np.zeros((len(pts), 3), int)
    totals[: len(shelf), 0] = 10                  # the shelf is still there: hit every frame
    totals[len(shelf):, 1] = 6                    # the cup's voxels: seen through in 6 frames
    totals[len(shelf):, 0] = 1
    out = H.vanished_regions(pts, owner, totals, np.ones(len(pts), bool), cfg())
    assert len(out) == 1 and np.linalg.norm(out[0]["centroid"] - cup.mean(0)) < 0.02
    # too few frames, or voxels already explained by an absent anonymous object: nothing
    t2 = totals.copy(); t2[len(shelf):, 1] = 2
    assert H.vanished_regions(pts, owner, t2, np.ones(len(pts), bool), cfg()) == []
    taken = np.zeros(len(pts), bool); taken[len(shelf):] = True
    assert H.vanished_regions(pts, owner, totals, np.ones(len(pts), bool), cfg(), taken=taken) == []
    # named voxels are not background: never a vanished region
    assert H.vanished_regions(pts, np.zeros(len(pts), int), totals, np.ones(len(pts), bool), cfg()) == []


def test_vanished_regions_only_within_allowed_voxels():
    pts = box((0.4, 0.1, 0.53), (0.48, 0.18, 0.63), res=0.01)
    totals = np.zeros((len(pts), 3), int); totals[:, 1] = 6
    ok = np.ones(len(pts), bool)
    assert len(H.vanished_regions(pts, np.full(len(pts), -1), totals, ok, cfg(), within=ok)) == 1
    assert H.vanished_regions(pts, np.full(len(pts), -1), totals, ok, cfg(), within=~ok) == []


def test_through_depth_keeps_a_slanted_floor_and_ignores_flying_pixels():
    h, w = 60, 80
    rows = np.arange(h, dtype=np.float32)[:, None]
    z = np.repeat(1.0 + 0.08 * rows, w, axis=1)           # a floor at a grazing angle: 8 cm per pixel row
    point = np.zeros((h, w, 3), np.float32); point[..., 2] = z
    point[30, 40, 2] = 0.5                                  # one flying pixel in front
    zmin, valid = H.through_depth(point, np.ones((h, w), bool))
    assert valid[20, 20] and abs(zmin[20, 20] - z[18, 20]) < 1e-6   # nearest depth of the 5 x 5 window
    assert zmin[30, 41] == 0.5                              # the near pixel is in its neighbours' windows

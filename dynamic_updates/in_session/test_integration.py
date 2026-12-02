"""The monitor inside the real pipeline code: DoVSG's InstanceFusion (track-level streaming: commits, re-match,
denoising, DoVSG's merge) fed through StreamingFusion's own fusion loop, on the ray-cast scene of
test_in_session.py. Only the detector, tracker and NOVIC are stand-ins: each frame's detection is the box's
rendered mask, with a tracker id that changes after the camera turns away (as BoT-SORT's does).

Needs the DoVSG fork (external/Scene-Graph-Generation): set SGG_ROOT, or it is read from configs/pipeline.yaml.
Skipped when it cannot be imported.

    python -m pytest dynamic_updates/in_session/test_integration.py -q
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import test_in_session as S  # noqa: E402  (scene, renderer)
from monitor import SessionChangeMonitor  # noqa: E402


def _sgg_root() -> str | None:
    if os.environ.get("SGG_ROOT"):
        return os.environ["SGG_ROOT"]
    try:
        import yaml
        cfg = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())
        return cfg["external"]["scene_graph_generation_root"]
    except Exception:
        return None


def _fusion_class():
    root = _sgg_root()
    if not root or not Path(root).exists():
        pytest.skip("DoVSG fork not found (set SGG_ROOT)")
    try:
        from object_fusion.instance_fusion import build_instance_fusion_class
        return build_instance_fusion_class(root)
    except Exception as e:  # open3d / scikit-learn / torch missing
        pytest.skip(f"DoVSG InstanceFusion not importable: {e}")


def build_view_dataset(frames: list[dict], pixel_indexes: list, masks: list):
    """A real DoVSG ViewDataset holding the rendered frames' voxel map (as build_view_dataset_parallel fills it)."""
    from dovsg.memory.view_dataset import Bounds, ViewDataset

    vd = ViewDataset.__new__(ViewDataset)
    vd.resolution = S.FakeVD.res
    lower = S.FakeVD.lower
    vd.bounds = Bounds.from_arr(np.stack([lower, lower + S.FakeVD.n * S.FakeVD.res], axis=1))
    vd.voxel_num = np.array([S.FakeVD.n] * 3, np.int32)
    vd.names = [f"{i:06d}" for i in range(len(frames))]
    vd.append_length_log = [len(frames)]
    vd.pixel_index_mappings, vd.pixel_index_masks = pixel_indexes, masks
    sums, counts = {}, {}
    for fr, pix, m in zip(frames, pixel_indexes, masks):
        for idx, col in zip(pix[m], fr["rgb"][m]):
            sums[idx] = sums.get(idx, 0) + col
            counts[idx] = counts.get(idx, 0) + 1
    vd.indexes_colors_mapping_dict = {k: sums[k] / counts[k] for k in sums}
    return vd


class Frames:
    def __init__(self, frames, dt):
        self.frames, self.times_s = frames, np.arange(len(frames)) * dt

    def load(self, i):
        return self.frames[i]

    def load_rgb(self, i):
        return self.frames[i]["rgb"]


def run_pipeline(scenario: str, monitor: bool = True, monitor_cfg: dict | None = None):
    """Renders the session, runs StreamingFusion's fusion loop with the real InstanceFusion (and the monitor).
    Returns (fusion, monitor or None, stream)."""
    from object_fusion.streaming import StreamingFusion

    InstanceFusion = _fusion_class()
    rng = np.random.default_rng(3)
    emb = rng.normal(size=128)
    fvd = S.FakeVD()
    frames, pixel_indexes, masks, detections = [], [], [], []
    for f in range(50):
        if f < 12:
            P, boxes, tid = S.pose(0), [(S.OLD, S.HALF, S.RED, 1)], 1
        elif f < 30:
            P, boxes, tid = S.pose(180), [(S.OLD, S.HALF, S.RED, 1)], 1
        else:
            P, tid = S.pose(0), 2  # the tracker lost the box while the camera looked away: a new id
            boxes = {"moved": [(S.NEW, S.HALF, S.RED, 1)], "removed": [], "static": [(S.OLD, S.HALF, S.RED, 1)]}[
                scenario]
        frame, pix, valid, ids = S.make_frame(fvd, P, boxes)
        frames.append(frame)
        pixel_indexes.append(pix.astype(np.int64))
        masks.append(valid)
        box_mask = ids == 1
        if box_mask.sum() >= 50:
            r, c = np.where(box_mask)
            e = emb + 0.1 * rng.normal(size=emb.shape)
            detections.append((np.array([[c.min(), r.min(), c.max(), r.max()]], float), box_mask[None],
                               np.array([0.9]), np.array([tid]), (e / np.linalg.norm(e))[None].astype(np.float32)))
        else:
            detections.append((np.zeros((0, 4)), np.zeros((0,) + box_mask.shape, bool), np.zeros(0),
                               np.zeros(0, int), np.zeros((0, emb.size), np.float32)))
    vd = build_view_dataset(frames, pixel_indexes, masks)
    fusion = InstanceFusion(downsample_voxel_size=0.025, spatial_weight=0.3, vis_weight=0.7, sim_threshold=0.55)
    mon = None
    if monitor:
        mon = SessionChangeMonitor({"frame_dt_s": 0.1, **(monitor_cfg or {})}, frames=Frames(frames, 0.1))

    def prepare():
        fusion.start_new_scan(vd)
        fusion.start_stream(vd, decode_fn=None, track_end_frames=10, min_merge_overlap=0.3)
        if mon is not None:
            mon.start(fusion, vd)

    stream = StreamingFusion({}, fusion, None, None, frame_names=vd.names, load_image=None,
                             frame_voxels=lambda i: (pixel_indexes[i], masks[i]), prepare=prepare,
                             session_monitor=mon)
    for i, (boxes, m, confs, tids, e) in enumerate(detections):
        stream._embedded[i] = (i, vd.names[i], boxes, m, confs, tids, e)
    stream._fusion_loop()
    if stream._errors:
        raise stream._errors[0]
    return fusion, mon, stream


def centroid_x(obj) -> float:
    return float(S.FakeVD().index_to_point(np.asarray(obj["indexes"])).mean(0)[0])


def test_control_without_monitor_keeps_a_ghost():
    """The problem: plain fusion keeps the box where it was and adds a second one where it is now."""
    fusion, _, _ = run_pipeline("moved", monitor=False)
    xs = sorted(centroid_x(o) for o in fusion.objects)
    assert len(xs) == 2 and abs(xs[0] - S.OLD[0]) < 0.06 and abs(xs[1] - S.NEW[0]) < 0.06


def test_moved_in_real_fusion():
    fusion, mon, stream = run_pipeline("moved")
    kinds = [e["event"] for e in stream.session_events]
    assert "moved" in kinds and "removed" not in kinds, kinds
    assert len(fusion.objects) == 1
    obj = fusion.objects[0]
    assert abs(centroid_x(obj) - S.NEW[0]) < 0.06
    assert sorted(set(obj["track_ids"])) == [1, 2]          # the first track's object, now holding the second
    assert obj["num_detections"] >= 20
    snap = fusion.snapshot()                                 # what the live / final graph is built from
    assert len(snap) == 1


def test_removed_in_real_fusion():
    fusion, mon, stream = run_pipeline("removed")
    kinds = [e["event"] for e in stream.session_events]
    assert kinds == ["absent", "removed"], kinds
    assert len(fusion.objects) == 0


def test_static_in_real_fusion():
    fusion, mon, stream = run_pipeline("static")
    assert stream.session_events == []
    assert len(fusion.objects) == 1 and abs(centroid_x(fusion.objects[0]) - S.OLD[0]) < 0.06
    assert sorted(set(fusion.objects[0]["track_ids"])) == [1, 2]   # the second look merged into the same object


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

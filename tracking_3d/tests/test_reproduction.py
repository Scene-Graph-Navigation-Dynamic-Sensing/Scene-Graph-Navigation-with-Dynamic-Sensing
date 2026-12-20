"""The packaged tracker must give the ids the evaluated configuration gave (outputs/unified_sg/m2/preds).

Needs the detection caches and saved ids; skipped where they are missing. Run from the repository root:
  CUDA_VISIBLE_DEVICES=<gpu> python -m pytest tracking_3d/tests/test_reproduction.py -q
"""
import os

import numpy as np

CACHE = os.environ.get("TRACKING_3D_CACHE", "outputs/unified_sg/cache")
REF = "outputs/unified_sg/m2/preds"


def _same_ids(name):
    from tracking_3d.data.sources import file_name
    ref = f"{REF}/{file_name(name)}__default.npy"
    if not os.path.exists(ref):
        print("skipped (no reference ids)", name)
        return
    from tracking_3d.eval.benchmark import run_one
    _, _, pred = run_one((name, "cuda"))
    assert (pred == np.load(ref)).all()


def test_living_room():
    _same_ids("living_room_s0_ep005")


def test_replica_office():
    _same_ids("replica:office_4")


if __name__ == "__main__":          # without pytest
    test_living_room(); test_replica_office(); print("ok")

"""Access to RelateAnything (relsgg), reused through sys.path like the other external repos.

RA_ROOT  the RelateAnything checkout   (default ~/SceneGraphNav/external/RelateAnything)
RA_CKPT  its model.pth                  (default: maelic/relsgg-vits16plus in the Hugging Face cache)
"""
from __future__ import annotations

import glob
import os
import sys

RA_ROOT = os.path.expanduser(os.environ.get("RA_ROOT", "~/SceneGraphNav/external/RelateAnything"))


def ra_checkpoint() -> str:
    path = os.environ.get("RA_CKPT")
    if path:
        return os.path.expanduser(path)
    hits = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--maelic--relsgg-vits16plus/snapshots/*/model.pth")))
    if not hits:
        raise FileNotFoundError("relsgg-vits16plus not in the Hugging Face cache; set RA_CKPT")
    return hits[-1]


if RA_ROOT not in sys.path:
    sys.path.insert(0, RA_ROOT)

from relsgg.api import RASTER_RES  # noqa: E402
from relsgg.checkpoint import build_model_from_ckpt, load_checkpoint  # noqa: E402
from relsgg.data.rasters import mask_raster  # noqa: E402
from relsgg.text.student import encode_texts_student, resolve_student_path  # noqa: E402

__all__ = ["RA_ROOT", "RASTER_RES", "ra_checkpoint", "load_checkpoint", "build_model_from_ckpt",
           "mask_raster", "encode_texts_student", "resolve_student_path"]

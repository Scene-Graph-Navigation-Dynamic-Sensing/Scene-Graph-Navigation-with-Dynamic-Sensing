"""Where the pretrained weights come from.

RA3D_RELSGG   RelateAnything's model.pth (default: maelic/relsgg-vits16plus from the Hugging Face Hub)
RA3D_DINOV3   DINOv3 ViT-S+/16, a Hugging Face model id or a local folder
              (default: facebook/dinov3-vits16plus-pretrain-lvd1689m; gated, accept its licence on the Hub)
"""
from __future__ import annotations

import os

RELSGG_REPO, RELSGG_FILE = "maelic/relsgg-vits16plus", "model.pth"
DINOV3 = "facebook/dinov3-vits16plus-pretrain-lvd1689m"


def relsgg_checkpoint() -> str:
    path = os.environ.get("RA3D_RELSGG")
    if path:
        return os.path.expanduser(path)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(RELSGG_REPO, RELSGG_FILE)


def dinov3_model() -> str:
    return os.path.expanduser(os.environ.get("RA3D_DINOV3", DINOV3))

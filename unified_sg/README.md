# unified_sg: one encoder for tracking, relations and naming

Goal: one backbone pass per frame gives a set of tokens for every object mask, and three heads share them:
tracking / re-identification against the memory graph, relations (`in`, `on`, `near`, `under`, `mounted_on`,
`part_of`, `connected_to`) and naming. Masks still come from Mask2Former, which stays a separate model.

This folder is new; nothing else in the repository is changed.

## M0: the shared encoder (done)

```
RGB ─► RelateAnything's DINOv3 ViT-S+/16 (frozen, 448x448) ─► feature map F [28 x 28 x 384]
masks ─────────────────────────────────────────────────────► per-object tokens
depth + pose + masks ─► per-object geometry
```

**Backbone.** RelateAnything (`maelic/relsgg-vits16plus`) fine-tuned its DINOv3 copy: compared with the released
DINOv3 ViT-S+/16 weights, its attention and MLP weights differ by about 5-10 % (relative norm). Its relation head was
trained on those features, so the shared backbone is RelateAnything's copy, with its learned fusion of three layers.
It is frozen. Inputs are resized to 448x448, as RelateAnything's API does.

**Tokens per object** (`encoder.py`, `SceneEncoder.object_tokens`):

| Token | Shape | How |
|---|---|---|
| `appearance` | 384 | RelateAnything's `SoftSpatialPool`: a box query attends over the whole feature map, biased by the mask coverage. Identical to the object feature inside RelateAnything's forward pass (checked) |
| `text` | 512, unit | `appearance` through RelateAnything's two object-name projections (trained with InfoNCE against object names from its text student), averaged |
| `mask_mean` | 384 | F averaged over the mask |
| `grid`, `grid_cov` | 16 x 384, 16 | 4x4 RoIAlign over the box (+10 %), and the share of each cell covered by the mask |
| `surround`, `surround_valid` | 4 x 384, 4 | F around the object (above, below, left, right; box x2; the object's mask excluded) |

**Geometry per object** (`geometry.py`): mask pixels (eroded by one pixel) lifted with depth and pose; centroid,
extent (5-95 % percentiles), 32-point shape (farthest-point sampling), and the 4 nearest objects with their offsets.

**Data** (`data/dynamic_scenes.py`): reader for the dynamic Infinigen episodes in
`/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/` (RGB, depth, instance ids, poses, events, scene graph per state).

## Run

Environment: `relateanything` (torch 2.15, transformers 5.24). RelateAnything is imported from
`~/SceneGraphNav/external/RelateAnything` (`RA_ROOT`), the checkpoint from the Hugging Face cache (`RA_CKPT`).

```bash
conda activate relateanything
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 python -m unified_sg.checks.m0_check \
    --episode /mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/house_s7003_ep000
```

Outputs in `outputs/unified_sg/m0/`: `m0_report.md`, `m0_metrics.json`, the token cache
`tokens_<episode>.npz`, and `features_<episode>.jpg`.

## Results

See `outputs/unified_sg/m0/m0_report.md`; summarised in `results_m0.md` next to this file.

## Next

- M1: naming head (user's own design).
- M2: track head: attention over current objects and the memory graph, 2D/3D pair cues as attention bias,
  Sinkhorn with a "new object" / "not found" option, then the Hungarian; presence check for memory objects that
  should be visible.
- M3: relation head: RelateAnything's relation transformer with 3D pair features, trained on the 7 relations.

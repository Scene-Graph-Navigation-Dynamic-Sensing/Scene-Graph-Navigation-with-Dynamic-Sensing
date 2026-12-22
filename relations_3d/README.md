# Relations

`sgn/relations` adds `on`, `in`, `near` and `mounted_on` edges between tracked objects. It is the inference part of
[RelateAnything3D](https://github.com/piumalnipun9/RelateAnything3D), which has the training code, the 3RScan data
pipeline, the evaluation and the full results.

## How it runs in the pipeline

`configs/pipeline.yaml -> stages` lists `relations` after `tracking`. For every processed frame, after the tracker has
given each detection its identity (`track_sequence(..., after_step=...)`), `RelationStage.step` passes the following
to RelateAnything3D:

| input | from |
|---|---|
| DINOv3 ViT-S+/16 map (672 px, 42 x 42 x 384) | perception's own backbone pass (`FrameRecord.fmap_full`), so there is no second backbone |
| object masks, full resolution | perception (`FrameRecord.masks`), labelled with the tracker's ids after this frame's merges |
| object 3D points | each track's voxel shape (`memory.Node.V`) |
| depth, intrinsics, pose | for the floor / ceiling / wall regions (`structure.py`) |

The relation head scores the pairs its sampler keeps. Pairs get 18 metric 3D cues (vertical gap, footprint overlap,
contact, containment, surface orientation, ...), which the head's 3D branch adds to its 2D geometry. At the end,
`RelationStage.edges` pools every frame:
- track ids are resolved through later merges;
- `on` and `mounted_on` keep one parent per object;
- `near` is symmetric;
- tracks with fewer than `min_hits` detections are dropped;
- the result is written to `relations.json`.

```json
{"edges": [{"subject": 12, "relation": "on", "object": 1000000, "score": 0.998,
            "subject_label": "sofa", "object_label": "floor"}, ...],
 "relation_frames": 143, "relation_ms_median": 202.0}
```

Floor, ceiling and wall regions have ids 1 000 000, 1 000 001 and 1 000 002 upwards. They only ever appear as the
object of an edge.

## Settings (`configs/relations.yaml`)

| key | |
|---|---|
| `head` | the RelateAnything3D head (stage 2, with 3D cues). Weights will be on the Hugging Face Hub; for now, the trained head on elgin. |
| `structure` | add floor / ceiling / wall regions from depth |
| `every` | score every n-th processed frame |
| `min_hits` | leave short-lived tracks out of the graph |
| `thresholds` | per-relation score thresholds; empty means the ones chosen on 3RScan validation scans (on 0.77, in 0.85, mounted_on 0.96, near 0.93) |

## Requirements

- `relsgg` (RelateAnything) installed: the relation head's architecture and its released checkpoint
  (`maelic/relsgg-vits16plus`, downloaded from the Hub or read from the cache with `HF_HUB_OFFLINE=1`).
- **A gravity-aligned world frame with z up.** The 3D cues and the floor / wall detection use height. The Infinigen
  houses and the dynamic episodes are z-up. Check other datasets before trusting their relations.
- Perception, not a detection cache. A cache has no images and no feature maps, so the stage is skipped with
  `--cache`.

## Accuracy and speed

On three Infinigen house episodes (same detector and tracker; RelateAnything3D `docs/results.md`), edge F1 is:
- on: 72.2 (released RelateAnything: 55.4; geometric rules: 50.0);
- mounted_on: 69.4 (62.1; 52.6);
- near: 6.9. Near is weak because Infinigen's ground truth calls everything within 1.5 m "near".

In this pipeline the stage takes about 200 ms per scored frame on a Quadro RTX 5000. That is
`house_s7003_v2_ep000` at stride 20 with ground-truth masks: 143 frames, 111 edges. Most of the time is the CPU
side (3D cues, structure regions). Use `every: 2` or more to halve it; the pooled graph needs only a few views of
each pair.

# Evaluating object relations on 3RScan / 3DSSG

Date: 2026-12-01. Branch `feat/obj-relation`. Code in `evaluation/relations/`,
relation rules in `scene_graph/builder/dovsg_relations.py` (support tree,
`next to`) and `scene_graph/builder/extra_relations.py` (walls, `attached to`,
`above`, `leaning against`).

## 1. Setup

**Data.** 60 scans of 3RScan (real RGB-D scans of bedrooms, bathrooms,
kitchens and offices). Ground truth is 3DSSG: human-labelled relations between
object pairs ("standing on", "attached to", "hanging on", "leaning against",
"higher than", ...).

**Same objects for every method.** All methods get the ground-truth object
segmentation from the 3RScan mesh labels, so detection errors are left out and
only the relation step is compared.

**Methods.**

| Method | What it is |
|---|---|
| Voxel geometry (ours) | DoVSG-style support tree (`on`, `inside`, `belong`) plus side edges (`next to`, `attached to`, `above`, `leaning against`), all from 3D points |
| RelateAnything | `maelic/relsgg-vits16plus`, a learned 2D scene-graph model. Scores 20 predicates per pair on each RGB frame; scores are pooled over every frame that shows both objects |
| Hybrid 1 | Geometry, but RelateAnything where geometry says "support unknown" |
| Hybrid 2 | Geometry, but RelateAnything wherever its score is at least 0.5 |

**Pipeline.**
1. `prepare_3rscan.py` builds the geometric graph per scan and stores it with
   the 3DSSG labels in `meta.json`. `--redo_relations` reruns only the
   geometry on scans already prepared.
2. `ra_predict.py` runs RelateAnything (separate conda env `relateanything`).
3. `score_relations.py` scores both against 3DSSG and writes `report_<model>.md`.

**Metrics.**

| Table | Question | Metric |
|---|---|---|
| A | Who supports each object? | Right parent; right parent and type (on / inside) |
| B | Semantic relations | Recall per GT predicate. RelateAnything: top-1 / top-3 over co-visible pairs. Geometry: over pairs whose subject is an object (3DSSG also lists "wall attached to floor" and the like) |
| C | Are the extra geometry edges right? | Per edge: GT agrees, GT contradicts, or GT says nothing about the pair; precision on the annotated ones |

## 2. Results (60 scans)

**A. Support parent (539 objects).**

| Method | Right parent | Right parent and type |
|---|---:|---:|
| Voxel geometry | 79.4% | 78.7% |
| RelateAnything | 81.4% | 78.3% |
| Hybrid 1 | 90.2% | 85.7% |
| Hybrid 2 | 90.5% | 85.7% |

**B. Semantic relations (recall).**

| GT relation | Geometry | RelateAnything top-1 | RelateAnything top-3 |
|---|---:|---:|---:|
| attached to | 18% of 77 | 14% | 51% |
| hanging on | 30% of 86 | 20% | 53% |
| leaning against | 0% of 6 | 0% | 0% |

**C. Extra geometry edges.**

| Predicate | Edges | GT agrees | GT contradicts | No GT on the pair |
|---|---:|---:|---:|---:|
| attached to | 64 | 40 | 0 | 24 |
| above | 118 | 3 | 0 | 115 |
| leaning against | 16 | 0 | 1 | 15 |

Every annotated `attached to` and `above` edge agrees with 3DSSG. Most
`above` pairs are not annotated (3DSSG has only 41 "higher than" pairs in the
60 scans); the most common ones are plausible (mirror above sink, lamp above
nightstand, water heater above washing machine).

## 3. How the extra edges were improved

Each step came from inspecting the failing pairs with their object labels.

| Step | Problem found | Change | Effect |
|---|---|---|---|
| 1 | Edges were computed on mesh vertices; a flat wall or picture has few, so contact read 0 | Sample 2500 points/m² over the mesh surfaces for the extra edges (the tree stays on vertices) | Edges appear at all |
| 2 | Pillows on a bed and lamps with a missed base were "attached to" | Anchor must reach the object's mid-height; object at least 0.30 m up; nothing within 0.25 m under its footprint | Precision 12% to 42% (17 scans) |
| 3 | A scan has no wall surface behind a mirror or picture | Contact measured to the wall plane within its extent (`_WallContact`) | Precision 42% to 56% |
| 4 | 3DSSG splits a room into several wall instances; structural pairs counted as misses | Map each wall edge to the GT wall next to the subject; recall only over object subjects | Fair scoring |
| 5 | Unannotated pairs counted as wrong ("above" read 0%) | Table C: agree / contradict / not annotated | Honest precision |
| 6 | Doors, windows, curtains, blinds stand on the floor, so the unsupported-only rule never tried them | Flush with a wall: on the floor, at least 0.5 m tall, 80% of points within 0.15 m of a wall plane | Recall: attached to 10% to 18%, hanging on 19% to 30%; no contradiction |

## 4. Limits

- Ground-truth objects: on the robot, detection errors come on top.
- 3DSSG is sparse, so `above` and `leaning against` cannot be scored fully.
- Geometry cannot tell "hanging on" from "attached to"; both count as hits.
- The remaining `attached to` misses are mostly objects the tree left as
  "support unknown" that the height or clearance checks block.
- This measures relation quality, not navigation: a goal-grounding experiment
  (with vs without relations) is the next step.

## 5. Reproduce (server)

```
conda activate scene_graph
cd ~/SceneGraphNav/code && git pull
DST=/home/ravindu/SceneGraphNav/results/relations_3dssg_extras
python evaluation/relations/prepare_3rscan.py --out "$DST" --redo_relations   # ~15-20 min, CPU
python evaluation/relations/score_relations.py --root "$DST"
```
Scans are read from `/mnt/ravindu/rvk_HDD/Ravindu/datasets/3rscan/3rscan_data`
(`--scans_dir` to change).

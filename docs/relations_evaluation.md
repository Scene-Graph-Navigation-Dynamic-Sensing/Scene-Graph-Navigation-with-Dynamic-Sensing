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
| Voxel geometry | 84.4% | 81.1% |
| RelateAnything | 81.4% | 78.3% |
| Hybrid 1 | 88.7% | 82.6% |
| Hybrid 2 | 88.9% | 82.7% |

Geometry was 79.6% / 78.8% before the local-top support test (step 7 below;
hybrids 90.4% / 85.9%). Geometry alone now beats RelateAnything; the hybrids
gain less because geometry leaves fewer objects "support unknown".

The gain is significant. Per object, on the same 539 objects:

| Test | Result |
|---|---|
| Right support parent | 79.6% to 84.4% (+4.8 points) |
| Objects corrected / broken | 27 / 1 |
| McNemar exact test (paired) | p = 2 × 10⁻⁷ |
| 95% CI of the gain (bootstrap over scans, 10,000 draws) | +2.9 to +7.1 points |
| Scans better / worse / unchanged | 19 / 0 / 41 |

The 19 improved scans are those with beds and sofas; no scan got worse. The
setting was chosen on these scans from two values (0.10 and 0.30 m), so a
check on held-out scans would remove any doubt of overfitting.

**B. Semantic relations (recall).**

| GT relation | Geometry | RelateAnything top-1 | RelateAnything top-3 |
|---|---:|---:|---:|
| attached to | 17% of 77 | 14% | 51% |
| hanging on | 29% of 86 | 20% | 53% |
| leaning against | 0% of 6 | 0% | 0% |

**C. Extra geometry edges.**

| Predicate | Edges | GT agrees | GT contradicts | No GT on the pair |
|---|---:|---:|---:|---:|
| attached to | 62 | 38 | 0 | 24 |
| above | 115 | 1 | 0 | 114 |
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
| 7 | Pillows on a bed, cushions on a sofa: the headboard or backrest puts the support's top (95th percentile) far above them, so they were "support unknown" (Replica: half of the wrong parents) | When nothing passes, measure the support's top under the object's footprint only (`support_occluded_max_gap_m: 0.10`) | Support parent 79.6% to 84.4%; attached to 18% to 17%, hanging on 30% to 29%. A 0.30 m gap (to bridge never-seen seats) gave 84.8% but attached to 13%, hanging on 22% |

## 4. Do relations help pick the right object? (goal grounding)

`evaluation/grounding/ground_3rscan.py`. For every class that appears at least
twice in a scan, one query names one of its objects by a 3DSSG relation that
only it has ("the bath cabinet next to the bathtub", "the curtain hanging on
the wall"): 98 queries in the 60 scans. The planner's prompt
(`task_planning/prompts.py`) answers each twice from the same geometric scene
graph: with the names-only room JSON (the planner before) and with relations
(relation to the receptacle, side edges, stale status). Model:
qwen2.5:7b-instruct through Ollama at temperature 0 (Gemini's free tier, 20
requests a day, is too small for 196 calls; the code runs either).

| Queries | n | Chance | Names only | Names + relations |
|---|---:|---:|---:|---:|
| all | 98 | 45% | 34% | 45% |
| our graph holds the queried relation | 49 | 47% | 53% | **71%** |
| our graph lacks it | 49 | 43% | 14% | 18% |
| 'next to' | 49 | 45% | 43% | 59% |
| 'hanging on' | 19 | 43% | 32% | 53% |
| 'on' | 21 | 47% | 24% | 24% |

When the scene graph holds the relation the user uses, relations raise the
right-object rate from 53% to 71%. When it does not (a missed support, a
missed wall attachment), neither mode does better than chance: the gain is
bounded by relation recall (sections 2 and 3). Below-chance names-only scores
come from the 7B model answering with the anchor ("the chair" for "the bag on
the chair") or another class; rule 6 of the prompt was added for this and
lifted names-only from 27% to 34% and relations from 43% to 45%. Raw answers:
`/mnt/ravindu/rvk_HDD/Ravindu/grounding_runs/qwen7b_v2/`.

## 5. With real perception: Replica (8 scenes)

Sections 2-4 build relations on 3RScan's ground-truth objects. Replica has
ground-truth objects but no ground-truth relations, so
`evaluation/relations/replica_relations.py` runs the same relation code twice
per scene: on the ground-truth object meshes (the reference: perfect
perception) and on the objects our pipeline fused from the Replica walkthrough
(the `replica_final` graphs). Pipeline objects are mapped to ground-truth
objects with the Replica evaluation's matches. The gap is what perception
costs; whether the rules are right is measured on 3RScan, not here.

| | Pipeline vs reference |
|---|---|
| Visible objects found by the pipeline | 222 of 348 (64%) |
| Support parent right, any relation (of found / of all) | 73% / 47% |
| Parent and relation right (of found) | 55% |
| `next to` recall / precision (both ends found) | 49% / 54% |
| `attached to` recall / precision | 35% / 32% |
| `above` recall / precision | 16% / 28% |

Support outcomes for the 222 found objects:

| Outcome | n | of found |
|---|---:|---:|
| Right parent, right relation | 121 | 55% |
| Right parent, other relation | 41 | 18% |
| Support object not found by the pipeline | 11 | 5% |
| Parent is a pipeline object with no ground-truth match | 19 | 9% |
| Wrong parent | 30 | 14% |

Per scene, parent right of found: office_1 94%, room_2 89%, office_4 78%,
office_0 76%, office_3 70%, office_2 69%, room_1 62%, room_0 61%. The living
rooms, with the most cushions and soft furniture, score lowest.

- **Missed objects (126) are mostly flat things on walls**: window 20, wall
  plug 16, blinds 14, vent 12, switch 8, and door, panel, pillar, pipe 14 --
  84 of the 126 (67%). They have almost no relief from the wall. Furniture and
  other navigation targets are mostly found (chair 37, lamp 24, table 15, bin
  10, sofa 6), so the misses cost `attached to` edges more than support.
- **Relation-type errors are "on" vs "support unknown"** (23 one way, 17 the
  other): something lies under the object but the gap to it is above
  `support_max_gap_m`.
- **Half of the wrong parents (15 of 30) are cushions on a sofa or chair**
  placed on the floor with support unknown. The camera never sees the seat
  under a cushion, so the fused sofa has no voxels there, and the sofa's
  backrest puts its top (95th-percentile height) far above the cushion.
  Ground-truth meshes have neither problem. Most other wrong parents are
  one object split in two (a chair on a chair, a table on a table).
- `above` is the weakest edge: it depends on exact gaps between objects, and
  fused objects have noisy edges.

**With the local-top support test (section 3, step 7)**, on the same
graphs: wrong parents halve (30 to 15) and the cushions are placed on their
sofa (10 of them as "inside" it, since they lie within its hull). Agreement
with the reference falls from 73% to 69% of found objects, because more
objects now get an object parent, and that parent is more often a pipeline
fragment with no visible ground-truth match (19 to 34) or an object the
pipeline missed (11 to 19). Replica measures agreement between two outputs
of the rules, not correctness; on 3RScan's human labels the same change
raises support accuracy from 79.6% to 84.4%, so it is kept.

Together with section 2: the rules are 84% right on human ground truth
(3RScan), and with real perception 69-73% of found objects keep the support
parent the rules give on perfect objects (Replica).

Report: `/mnt/ravindu/rvk_HDD/Ravindu/relations_replica/report.md`.

## 6. Scene updates: Infinigen dynamic episodes (6 episodes)

Six episodes of one Infinigen living room (`living_room_s0_ep000`-`ep005`),
each walked twice while objects are moved, removed, carried with their
support (a side table pushed with a lamp on it) or removed with it (a side
table taken away with its lamp, "group remove"). Every frame has exact depth
and pose and every change has ground-truth scene graphs before and after
(`scripts/prepare_infinigen_episode.py`). The memory graph is built from the
first pass; the co-visibility update (covis) and the DoVSG baseline then
update it from the frames after the last change, and
`evaluation/dynamic/score_infinigen_update.py` scores each ground-truth
change.

| Method | Change | Changed objects in memory | Right | Removed instead of moved | Left in place | Not in memory |
|---|---|---:|---:|---:|---:|---:|
| covis | carry (support moved) | 3 | 1 | 1 | 1 | 6 |
| covis | group remove | 2 | 2 | - | 0 | 2 |
| covis | move | 1 | 0 | 1 | 0 | 11 |
| DoVSG | carry (support moved) | 3 | 0 | 0 | 3 | 6 |
| DoVSG | group remove | 2 | 2 | - | 0 | 2 |
| DoVSG | move | 1 | 0 | 0 | 1 | 11 |

| Method | False changes on unchanged objects | Ground-truth objects split into several | Support parent right |
|---|---:|---:|---:|
| covis | 1 | 11 | 81% of 85 |
| DoVSG | 0 | 11 | 79% of 90 |

- **Perception decides the result.** The memory graphs hold 95 of 219
  countable ground-truth objects (43%); 20 of the 26 changed objects (77%)
  are not in memory, so neither method can act on them. Small objects
  (books, decorations) and the side tables are rarely detected; the sofa is
  split into 3-5 objects in every episode.
- **Where an object is in memory**, covis does better on carried objects:
  in ep000 it moved the lamp with its side table and kept its id
  (0.31 m), where DoVSG left the lamp in place and added a duplicate. DoVSG
  leaves every moved or carried object in place.
- **Group remove**: both methods remove the lamp, because the new visit sees
  it missing. The side table under it was never in memory, so the
  support-based rules (unseen children of a removed support) were not
  exercised; the unit tests cover them.
- Covis made one false change (an unchanged object removed) against none for
  DoVSG.
- **With the local-top support test** (section 3, step 7), all six episodes
  rebuilt and updated again: per ground-truth object in both runs, the
  support parent is unchanged for 82 of 83 (memory), 79 of 80 (covis) and
  84 of 85 (DoVSG). The one change is the same object each time (ep004 books,
  "support unknown" to "on cabinet", as in the ground truth); none got worse.
  These rooms have few soft objects on furniture, so the test mainly shows
  the fix breaks nothing.

Per-episode reports and the summary:
`/mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark/` (`summary.md`); with the
fix: `/mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark_occ/`.

## 7. Limits

- Sections 2-4 use ground-truth objects; section 5 shows what real perception
  costs (Replica has no ground-truth relations, so only the gap is measured).
- 3DSSG is sparse, so `above` and `leaning against` cannot be scored fully.
- Geometry cannot tell "hanging on" from "attached to"; both count as hits.
- The remaining `attached to` misses are mostly objects the tree left as
  "support unknown" that the height or clearance checks block.
- Grounding uses a 7B local model; a stronger model (Gemini) should make
  fewer anchor mistakes, so the names-only baseline here is on the low side.

## 8. Reproduce (server)

```
conda activate scene_graph
cd ~/SceneGraphNav/code && git pull
DST=/home/ravindu/SceneGraphNav/results/relations_3dssg_extras
python evaluation/relations/prepare_3rscan.py --out "$DST" --redo_relations   # ~15-20 min, CPU
python evaluation/relations/score_relations.py --root "$DST"
# goal grounding with a local model (ollama serve on GPU 1, models on the HDD)
CUDA_VISIBLE_DEVICES=1 OLLAMA_MODELS=/mnt/ravindu/rvk_HDD/Ravindu/ollama_models ollama serve &
ollama pull qwen2.5:7b-instruct
python evaluation/grounding/ground_3rscan.py --root "$DST" --backend ollama \
    --out /mnt/ravindu/rvk_HDD/Ravindu/grounding_runs/qwen7b
```
Replica (needs the `replica_final` graphs; ~4 min per scene, CPU):
```
python evaluation/relations/replica_relations.py --out /mnt/ravindu/rvk_HDD/Ravindu/relations_replica
```
Infinigen update benchmark (one GPU per call; large files go to WORK on the HDD):
```
GPU=1 evaluation/dynamic/run_infinigen_benchmark.sh /mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/living_room_s0_ep00{0,1,2}
python evaluation/dynamic/summarize_infinigen.py /mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark/*.json
```
Scans are read from `/mnt/ravindu/rvk_HDD/Ravindu/datasets/3rscan/3rscan_data`
(`--scans_dir` to change).

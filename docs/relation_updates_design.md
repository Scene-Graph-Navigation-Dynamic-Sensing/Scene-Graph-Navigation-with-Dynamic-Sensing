# Keeping object relations correct when the scene changes

Date: 2026-12-01. Branch `feat/obj-relation`. It covers what happens to
relations when objects are removed, moved or added, scenario by scenario, and
settles each problem. It was written before the code; section 8 says what was
built and what was not.

**Revision (2026-12-01, after review): R4 "carry" and R7 pose versions were
dropped.** The robot (Go2) only navigates; it never grasps or carries. The
scene changes between visits, not during a task. So an object the new video
did not observe is not guessed into a new place by a rigid move: it is marked
**stale** (R3) and the robot looks again when it needs it, starting at its
`last_parent`. The rows and rules below that mention carrying are kept as
the record of the first design and marked *superseded*.

**Revision 2 (2026-12-01): a support and what is on it are one group.**
Checking the co-visibility gate showed two gaps. (1) The gate judges each
object by rays through its own voxels, and its neighbour gate gives a cup's
see-through evidence weight only while its references (the table, background
within 0.15 m) are still there. When the table leaves, the cup's evidence
loses its certifier, so the cup is *deferred*, became stale, and kept its
voxels floating where the table top was. (2) Move matching only offers
*absent* objects, so a deferred cup re-detected on the moved table became a
new object `cup_1`: the same cup twice. The rules now are:

| What the video saw | An object on that support it did not observe |
|---|---|
| Support present | unchanged |
| Support removed | **removed with it, inferred** (graph, map, dynamism; id retired). Parts too. |
| Support moved, the object re-detected on the support's new place (or near its old place shifted by the support's move) | **moved**, id kept (`decide._group_moves`, `group_moves: true`) |
| Support moved, the object not found | **stale**: voxels shifted with the support (it cannot float at the old place), `last_parent` = the support, no side edges; the next visit tests it there |
| The object itself observed | its own evidence wins |

A cup seen *present* on a removed table is logged: its support's removal may
be wrong. Inferred removals are listed apart (`removed_with_support_inferred`
in the update summary) and teach the dynamism model nothing. Supersedes R2
and R3 below where they differ.

## 1. How relations are stored now

An object can have many relations, kept in three places:

| Store | Edges | Per object |
|---|---|---|
| Support tree (DoVSG `SceneGraph`) | `on`, `inside`, `belong` | exactly one parent |
| `graph.next_to` | `next to` (lateral, symmetric) | any number |
| `graph.relations` (new, `extra_relations.py`) | `attached to`, `above`, `leaning against` | any number |

`graph.walls` holds the vertical planes found by RANSAC (`wall_0`, `wall_1`, …).
They are targets of `attached to` and `leaning against`, but they are not tree nodes.

So the graph is a mesh: a tree for support, with typed side edges on top.

## 2. How updates reach the relations now

Three update methods exist. All of them end in the same function,
`scripts/update_scene_graph.update_scene_graph(history_graph, removed_ids, objects, view_dataset, cfg)`:

| Method | Where | Moves |
|---|---|---|
| DoVSG baseline | `scripts/update_scene_graph.py` | **No move event.** The old place is seen through, so the object is removed. It is then detected as new and gets a new id. |
| Co-visibility gate (batch) | `dynamic_updates/covis_gate/run_covis_update.py` | **Moves are detected** (`decide.associate`, Hungarian with a receptacle prior). The object keeps its id and records `moved_from` and `moved_to`. Its id is passed in `removed_ids`, so its node is taken out and placed again at the new position. |
| Co-visibility gate (live) and Dynamic_Attention | `covis_gate/online/update_graph.build_graph` | Same as batch. Called again and again while the video plays. |

Inside `update_scene_graph`:

1. `remove_nodes` deletes the removed and moved nodes, together with their
   whole subtree. It returns the **orphans**: descendants that still exist.
2. `build_scene_graph_dovsg(history_graph=…)` keeps every other node with its
   old parent. It places new nodes, moved nodes and orphans from their current
   voxels.
3. `next_to` is recomputed over all objects.
4. The extras are recomputed over all objects. Walls are found again by RANSAC
   on the whole map.

The good part: side edges are rebuilt every time, so an edge to a removed
object cannot survive. The open problems are listed below.

## 3. Scenarios

Labels from the co-visibility gate: **present** (seen in place), **removed**,
**moved**, **deferred** (not seen well enough to decide; it keeps its old
state), **added**.

"Today" means the behaviour of the current code.

### A. Removal

| # | Scenario | Today | Problem | Resolution |
|---|---|---|---|---|
| A1 | A free object is removed (a chair with no children). | The node is deleted. Its `next to`, `above` and `attached to` edges vanish on recompute. | none | Keep as is. |
| A2 | A support is removed and its children are removed too (a tray and its cups taken away). | All of them are deleted. | none | Keep as is. |
| A3 | A support is removed, and its child is seen still present (a cup on a box; the box is removed and the cup now sits on the floor). | The cup is an orphan. It is placed again from its voxels. | The cup's **old voxels** are 30 cm up, so it is placed in mid-air: "support unknown" under the floor root. The extras may then call it `above` something or `attached to` a wall. | A present cup was seen where it is. If it was seen at the old height, the box removal was probably wrong (depth error). `keep_redetected` and the gate's neighbour coupling exist for this. If geometry still finds no support, mark the cup **unsupported-after-change** and exclude it from `attached to` and `above` (rule R3). |
| A4 | A support is removed, and its child is **deferred** (a book on a shelf; the shelf is removed; the book's area was not seen). | The book is an orphan, placed again at its old voxels, floating. | Same false-edge risk as A3. Worse, the book is probably gone with the shelf. | Mark the book **stale**: keep it under the root with relation `unknown`, store `last_parent = shelf_0`, and add no extra edges for it (R3). The planner reports "last seen on shelf_0, which was removed". The next visit decides it. |
| A5 | A removed object was the target of side edges (a lamp `above` a table; the table is removed). | The lamp's `above` edge is recomputed. It points to whatever is now below, or to nothing. | none | Keep as is. |
| A6 | A false removal (depth error on a thin object). | The object and its edges are dropped. | The relations simply follow the object decision. | Not a relation problem. It is handled upstream (`keep_redetected`, colour test, presence head). |
| A7 | A part's object is removed (a drawer with a handle). | The handle is an orphan, placed again at its old voxels. | A handle with no object is meaningless. | Parts (`belong`) are **intrinsic**: a removed object removes its parts too (R2). |

### B. Moves

| # | Scenario | Today | Problem | Resolution |
|---|---|---|---|---|
| B1 | An object moves alone (a mug from the table to the sink), covis path. | The id is kept. The node is placed again: `on sink_0`. Side edges are recomputed. | none for spatial edges | Keep as is. Spatial edges (`on`, `inside`, `next to`, `above`, `attached to`, `leaning against`) always come from current geometry. |
| B2 | The same move, DoVSG path. | Delete plus add, with a new id `mug_1`. | Identity is lost. | **Do not change it.** The DoVSG path is the published baseline, and changing its behaviour would change the baseline numbers. Moves are a feature of the covis gate. Document this. |
| B3 | A support moves with its children, all seen at the new place (a tray with two cups carried to another table). | The tray and both cups are matched as moved. Each is placed again in base-height order, so the cups are `on tray_0` again. | none | Keep as is. |
| B4 | A support moves; its children are not seen at the new place, and the old place is seen empty. | The children are absent and unmatched, so they are removed. | That may be right, or the cups may be hidden at the new place. | Left to the gate (the neighbour coupling with `on` weight 0.8 already models it). The relations follow its decision. |
| B5 | A support moves; a child is **deferred** at the old place and not seen at the new place. | The child is an orphan, placed again at its old voxels, floating where the tray was. | A false floating object, possibly with false extra edges. | *Superseded:* carry with the support's rigid move (R4). **Now:** the child is stale (R3) with `last_parent = tray_0`; the robot looks for it on the tray at its new place. |
| B6 | An object with parts moves (a cabinet with a door and a handle). | Parts are orphans. Their voxels stay at the old place. | Parts are left behind. | *Superseded:* carry parts with their object. **Now:** a deferred part of a moved object is stale (R3); a part observed at the new place is placed by geometry. |
| B7 | A wall-mounted object moves (a picture moved to another wall). | The id is kept. `attached to` is recomputed against the new wall. | Correct only if wall ids are stable. Today RANSAC runs again and may renumber walls. | Persistent walls (R5). |
| B8 | A small push below the move threshold (a mug slid 5 cm). | Not detected. Old voxels and old edges stay. | Edges are a little out of date. | Accept. Geometric rules have 5–10 cm tolerances, so edges are unchanged at this scale. |
| B9 | Two identical objects swap places (two white mugs). | The Hungarian may swap their ids. | Identity is ambiguous by nature. Edges stay correct, because they come from geometry. | Accept and document. Nothing better is possible from appearance. |

### C. Additions

| # | Scenario | Today | Problem | Resolution |
|---|---|---|---|---|
| C1 | A new object on an existing support (a laptop put on a desk). | It gets a new id and is placed `on desk_0`. Side edges are recomputed. | none | Keep as is. |
| C2 | A new object under an existing floating object (a table put under a pendant lamp). | The lamp's `above` edge is recomputed: `above table_3`. | none | Keep as is. |
| C3 | A new object between existing ones (a box put between a cup and a table). | Physically the cup must have moved, so it is a move (B1). If the cup was not re-observed, its old voxels now intersect the box. | rare; a geometric conflict | Tree placement uses strictly lower bases, so the cup still lands on the box or the table. Accept. |
| C4 | Id reuse across visits. | `renumber` avoids the ids in the current memory only. A removed `mug_0` leaves the memory, so a later new mug can become `mug_0` again. | Any cache keyed by id (future learned predicates, dynamism history) would confuse the two mugs. | Add archived ids (`Dynamism.archive`) to the taken set, so an id is never reused (R6). |

### D. Partial views, walls, repeated builds

| # | Scenario | Today | Problem | Resolution |
|---|---|---|---|---|
| D1 | The new video sees only part of the room. | Unseen objects are deferred and keep their voxels. Their edges are recomputed from the same geometry, so they come out the same. | none, except the stale cases A4 and B5 | Covered by R3. |
| D2 | Walls are partly hidden by a new object (a wardrobe in front of a wall). | Object voxels are removed before RANSAC, so a wall may be split or lost and renumbered. | Edges point to a wall id that changes. | Persistent walls (R5). |
| D3 | Live updates call `build_graph` many times while the video plays. | Wall RANSAC runs on the whole map every call. | Wasted time, and walls may flicker between calls. | Walls come from the memory once and are reused (R5). `ChangedMap` only changes object voxels, so the background, and with it the walls, does not change. |
| D4 | The robot explores a new area, so the map grows. | RANSAC runs on the larger map. | New walls must not renumber old ones. | R5 matches new planes against the memory's walls. Only planes with no match get new ids. |
| D5 | A wall is physically removed (renovation). | — | Very rare. | Out of scope. Walls are permanent until a full rebuild. |

### E. Learned predicates (future, RelateAnything or VLM)

| # | Scenario | Problem | Resolution |
|---|---|---|---|
| E1 | Every update re-scores every pair with the model. | Too slow, especially in live mode. | Cache scores per pair; re-score a pair only when one side was added or moved this visit (the update knows which). R7 pose versions were dropped; add them back with the cache if it needs them. |
| E2 | A cached semantic edge on a moved object (`hanging on` the old hook). | Stale meaning. | Semantic predicates about position are spatial: drop them when a pose version changes. Re-scored on the next build. |
| E3 | A cached intrinsic semantic edge (`knob opens drawer`). | Must survive the move. | Intrinsic: kept with the id (R2). |

## 4. Rules (the resolved design)

**R1. Two kinds of edges.**
- *Intrinsic*: `belong` (part of), and later functional edges between a part
  and its object (`opens`, `controls`). They move with the object and are
  removed with it.
- *Spatial*: everything else. Spatial edges are always derived from current
  geometry and never carried.

**R2. Parts follow their object.** When an object is removed, its deferred
parts are removed. When it moves, a deferred part is stale like any other
unseen descendant (R3); a part the new video observed is placed by geometry.

**R3. Stale objects get no inferred spatial edges.** An object is *stale* when
its support (any ancestor) was removed or moved and the new video did not
observe it.
- A stale object stays under the root with relation `unknown` and
  `last_parent` (where the robot looks again).
- It is excluded from every side edge: `next to`, `attached to`, `above` and
  `leaning against`, as subject and as object. (The first design kept
  `next to`; the review dropped it, since the position is not known.)
- It stays stale until a later visit observes it. That visit places it again
  from geometry, even if nothing else in the scene changed.

**R4. Carry with a rigid move.** *Superseded (see the revision note at the
top); kept for the record.* For each moved object, estimate its rigid
transform from old voxels to new voxels:
- Start from the centroid translation, with yaw from the footprint principal
  axis.
- Refine with point-to-point ICP when both clouds have more than 200 points.
- Fall back to translation only if ICP fitness is below 0.3.

Apply the transform to its parts (always) and to its deferred descendants
(children, grandchildren). Mark carried objects `carried: true` and give them a
new pose version. Nothing is carried for a present or removed object.

**R5. Persistent walls.**
- Walls are found once on the memory map and stored in the pickle (`graph.walls`).
- On update, start from the memory's walls. RANSAC runs only when the map has
  grown. A new plane matches an old wall if the normals are within 10° and the
  offsets within 0.10 m; matched planes keep the old id.
- Unmatched planes get the next free id. Old walls are never dropped by an update.
- Seed RANSAC with a fixed seed, so a rebuild of the same map gives the same walls.

**R6. Ids are never reused.** `renumber` adds archived ids to its taken set.

**R7. Every object has a pose version.** *Dropped with R4.* It is an integer, incremented when
the object is added, moved or carried, and stored in the instance object.
Learned edges are cached under `(subject, object, v_subject, v_object)`.

**R8. Edge record format** (`graph.relations` and the JSON):
```
{"subject", "predicate", "object",
 "kind": "spatial" | "intrinsic",
 "source": "geometry" | "relateanything" | "vlm",
 "status": "current",            # a pair cache may add "cached"
 "confidence": float}            # learned predicates only; geometry keeps its measure
                                 # ("contact", "gap_m", "tilt_deg")
```
Tree edges keep their place in the tree. The JSON node also gets
`status` (`stale` or null), `last_parent` when stale, and the
existing `moved_from` / `moved_to`.

**R9. Geometry is recomputed in full; only learned predicates are incremental.**
The geometric extras are cheap: a few KD-tree queries per object. Recomputing
all of them every build is simpler and cannot leave a stale edge. Incremental
"dirty set" logic is only worth it for the model calls (R7).

## 5. Decisions taken, and why

| Question | Decision | Why |
|---|---|---|
| Add move detection to the DoVSG path? | No | It is the baseline. The covis gate already detects moves. |
| Incremental recompute for geometry? | No (R9) | Full recompute takes milliseconds per object and can never leave a stale edge. |
| Feed the new edges to the covis neighbour gate (`evidence.RELATION_WEIGHT`)? | Not now | It would change the gate's validated numbers. Test later as an experiment: `attached to` around 0.8, `leaning against` around 0.6, `above` 0. |
| Use `attached to` targets as receptacles in the dynamism prior (a picture's receptacle is `wall_2`, not the floor)? | Yes, after R5 | Today an unsupported object's receptacle is the floor root, which is wrong for wall-mounted objects. This needs stable wall ids first. |
| Keep a stale object or drop it? | Keep it, marked | Dropping unseen objects is the false-removal failure the covis gate was built to avoid. |

## 6. Open questions

1. *Closed by the revision:* carrying chains and the R4 rotation no longer
   apply.
2. **A stale object's voxels stay in the map** at its last known place until
   a visit observes that place. Navigation treats them as an obstacle there.
   No time-out yet.
3. **Where R3 lives.** The labels (deferred, moved) are known in
   `run_covis_update.py` and `online/update_graph.py`, not in
   `update_scene_graph`. Proposal: pass an optional
   `object_status = {id: "present" | "moved" | "deferred"}` into
   `update_scene_graph`. (Done: `status=`.) The DoVSG path passes nothing and
   behaves as today.

## 7. Implementation order

| Step | What | Files | Test (server) |
|---|---|---|---|
| 1 | R5 persistent walls, fixed seed, cache in live mode | `extra_relations.py`, `dovsg_relations.py` | the same map twice gives the same ids; a plane shifted 3 cm keeps its id; a new plane gets a new id |
| 2 | R6 no id reuse | `scripts/update_scene_graph.renumber`, covis callers | an archived `mug_0` is not given to a new mug |
| 3 | R8 edge records (`kind`, `source`, `status`) and JSON fields | `extra_relations.py`, `serializer.py` | serializer round trip |
| 4 | R2, R3 and R4: `object_status`, carry transform, stale handling | `dovsg_relations.remove_nodes`, `update_scene_graph`, covis `run_covis_update.py` and `online/update_graph.py` | scenarios A3, A4, A7, B5 and B6 as synthetic unit tests, using `_Graph` stand-ins as in `tests/unit/test_extra_relations.py` |
| 5 | Dynamism receptacle from `attached to` | covis `run_covis_update.py` step 7 | a wall picture's receptacle is `wall_k` |
| 6 | R7 pose versions and a pair cache, built together with the learned-predicate step | later | — |

End-to-end checks on recorded data, after step 4:
- `lap_in_1` → `lap_remove_2` (removal), plus a recorded video pair with a move, run with covis.
- Check that no edge points to a removed id, no floating stale object has
  `above` or `attached to`, and moved objects keep their ids and parts.

## 8. What was built (2026-12-01)

New module `scene_graph/builder/relation_updates.py`; tests in
`tests/unit/test_relation_updates.py` (not run yet; they run on the server).

| Rule | Status | Where |
|---|---|---|
| R2 parts follow their object | done | `plan_status_update` (`remove`) |
| R3 stale objects | done | `plan_status_update`, `build_scene_graph_dovsg(node_status=)` puts them under the root with relation `unknown`; `compute_next_to(exclude=)` and `compute_extra_relations(exclude=)`; `seen_again` places them again |
| R4 carry with a rigid move | **dropped** | first built, then removed in the review (revision note at the top) |
| R5 persistent walls | done | `match_walls`; `extra_relations.wall_update: keep` (default) or `refit` |
| R6 ids never reused | done | `graph.retired_ids`; all five `renumber` callers add `retired_ids(memory graph)` |
| R7 pose versions | **dropped** | with R4 |
| R8 edge records | done for geometry | `kind`, `source`, `status` on every extra edge and every `next to` edge; JSON nodes get `status` and `last_parent` |
| Step 5, dynamism receptacle from `attached to` | **not done** | see below |

How it is wired: `update_scene_graph(..., status=None)`. The
co-visibility gate (batch and live) passes its final labels as `status`. It
also takes the update path when nothing changed but a stale object was seen
again (`seen_again`), so that object is placed again. The DoVSG and projection methods
pass nothing, so they behave as before, apart from R5 and R6.

Persisted on the graph (pickle): `walls`, `relations`, `retired_ids`,
`object_status` ({id: "stale"}), `last_parent`. An earlier
visit's mark stays while the object is still not observed. A stale
object that is observed again is taken out and placed again from its voxels
(`replace`).

**Why step 5 was not done.** The gate's association prior compares a memory
object's receptacle counts with the receptacle of the candidate in the new
video's graph (`decide.associate`, `obs_parent`). That graph has its own wall
ids, which are not mapped to the memory's walls. If wall-mounted objects
counted `wall_2` as their receptacle, the new video would still report the
floor root, and the prior would fall for exactly the objects the change aims
at. Doing step 5 needs the new video's walls matched to the memory's (after
the relocalisation transform) first. It is left until then.

Known limits:
- Memory graphs saved before walls existed have no `graph.walls`, so every
  live rebuild runs RANSAC again. Rebuild those memories once with the extras
  on.

Server commands:
```
conda activate scene_graph
git pull
pytest -q tests/unit/test_relation_updates.py tests/unit/test_extra_relations.py \
    tests/unit/test_next_to_relation.py tests/unit/test_inside_relation.py tests/unit/test_support_contact.py
```
Then one covis update with a move, for example the live replay in
`dynamic_updates/covis_gate/online/README.md`. In the saved JSON, check that
moved objects keep their ids, no edge points to a removed id, and stale
nodes have `status` and no side edges.

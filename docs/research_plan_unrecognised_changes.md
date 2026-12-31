# Research plan: changes the detector never recognised

**Working title:** *Recognition-free change hypotheses for language-driven object search in changing scenes*

Status: v2, 2026-12-16. Replanned against `main` at `3647a9d` (PR #11 merged). Final evaluation: 2027-04-27.
Related: `research_papers_2026/` (papers and notes), `research_papers_2026/PAPER_GOALS.md`.

---

## 0. What `main` gives us (3647a9d), and what changed from plan v1

| Part | State on `main` | What it means for this plan |
|---|---|---|
| Front end | YOLOE-26x prompt-free (`yoloe_clean`): masks, names and 512-d embeddings in one pass. Naming and fusion use YOLOE's own embedding (`sim_threshold` 0.439). | **The Infinigen benchmark we used for E0 was built on 2026-12-02 with the old front end** (`bench_code` @ `59b8180`: Mask2Former panoptic, CLIP embeddings). The "20 of 26 changed objects not in memory" figure is a Mask2Former number. It must be measured again with YOLOE (Phase 0b). |
| Planner tool (PR #11) | `get_yoloe_similarity` (`task_planning/yoloe_similarity_tool.py`): the command is embedded with YOLOE's text tower and compared with the stored node embeddings. The tool is **off** for graphs whose `embedding_space` is not `"yoloe"`. An id without an embedding gets `null`. | The semantic score in M6 reuses this tool. Hypothesis nodes can carry a YOLOE embedding, or `null` when they have none. The benchmark graphs (CLIP) must be rebuilt, or the tool is off for them. |
| Live update (PR #9) | covis runs online (`covis_gate/online/engine.py`): per-keyframe voxel evidence on the GPU, belief, Chow decisions, relocalisation. | **Changed in Phase 1:** M1 to M3 are built first in the batch path (`run_covis_update.py`), because the Infinigen benchmark runs that path. Moving them into the online engine is Phase 2 (see §12). |
| New geometry | `covis_gate/online/novelty.py` already finds **new geometry without recognition**: points more than 5 cm from every memory voxel, seen in at least 3 keyframes, clustered with DBSCAN. | **M3 is half-built.** Today a region is used only to tell the detector where to look (`novel_trigger_*`). Additions happen only for *detections* that are "unexplained" (`decide.py`). A region the detector does not name is dropped. The change: keep it as an `appeared` hypothesis. |
| Absence evidence | `evidence.py`: hit, through and occluded counts per memory **object**. Background voxels are used only as a certifier (P = 1). | M2 is still needed. An unrecognised object sits inside the background, so its removal is never tested. |
| 3D tracker | `tracking_3d/` and `unified_sg/` are on `main` (IDF1 0.96), but **not wired into the mapping pipeline**. Only `relations/` imports its DINOv3 features. | M4 must not depend on the tracker merge. Promote hypotheses with `decide.py`'s association (0.3 shape + 0.7 cosine). Use the tracker later, if it is merged in time. |
| Object search | `task_planning/object_search.py`: mark places searched, turn on the spot, verify, write back. `evaluation/dynamic/eval_object_search.py` checks this offline on Infinigen. | M6 extends the candidate list. E2 extends the offline check. |

---

## 1. The gap

### 1.1 In the literature
2026 work on keeping a scene graph useful in a changing scene follows two lines that don't meet.

| Line | Examples | What it does | What it assumes |
|---|---|---|---|
| Object search with memory of moved objects | O-STaR (2611.39028), HSGNav (2611.10547), IGV-RRT (2603.21887), PSG-Nav (ICML 2026), CMAR-search (ICRA 2026), SSMG-Nav (ICRA 2026), Predictive STSG (RA-L 2026) | Belief over where an object is. An LLM or VLM ranks the places to search. | It learns that the world changed **only from recognised detections**: the target, or another named object seen in passing. |
| Geometric change detection | Khronos (RSS 2024), "Objects Can Move" (ICCV 2023), DSG (2609.00619), OASIS-Map (2607.14899) | Finds changes from geometry, without needing to recognise the object. | Stops at keeping the map correct. **Never feeds a search planner or an LLM.** |

**Gap:** a change the open-vocabulary detector does not recognise is invisible to every language-driven search method. Our own pipeline has the same blind spot. It finds the new geometry (`novelty.py`), then drops it when no detection explains it.

### 1.2 In our own data
- **Old front end (Mask2Former, 2026-12-02):** memory held 95 of 219 countable objects (43%); 20 of 26 changed objects were not in memory.
- **Real video, Mask2Former:** the iron put on the desk was never added (`reports/update_detector_test_2026-11-27.md`). YOLOE did add it.
- **Current front end:** not yet measured on Infinigen. On Replica, YOLOE finds 52 of 72 objects versus 50 of 72 for Mask2Former, so the gap shrinks a little. It does not close: 28% of Replica objects are still missed.

### 1.3 Why our system is placed to do this
- covis already has recognition-free evidence for both directions: through-counts for absence, and novelty regions for new geometry.
- The work is in **keeping** that evidence when no detection explains it, **representing** it so an LLM and a search policy can use it, and **evaluating** it against search methods that use detections only.

---

## 2. Research questions and hypotheses

| | Research question | Hypothesis (falsifiable) | Decision rule |
|---|---|---|---|
| RQ1a | How big is the unrecognised share with the current YOLOE front end? | **H1a:** at least 30% of changed objects are not in the YOLOE memory graph. | Under 15%: the gap is small in simulation. Re-weight towards the real robot (noisy depth, harder scenes) and the "weak detection" plan B (section 9). |
| RQ1b | How much of that change can depth observe? | **H1b:** at least 50% of changed objects not in memory are geometrically observable. | Under 30%: no-go. Plan B. *Mask2Former benchmark: 76%, GO (section 11).* |
| RQ2 | Can recognition-free evidence detect these changes reliably? | **H2:** recall of at least 50% on observable unrecognised changes, at most 1 false change per episode, and no drop in recall on recognised changes. | Precision under 0.5 or more than 3 false changes per episode: tighten filters before RQ3. |
| RQ3 | Do anonymous hypotheses improve object search after changes? | **H3:** at least 20 points higher success for targets moved or added without being recognised, with path length on unchanged targets at most 1.3×. | Paired test (section 6.4). |
| RQ4 | Can a prompt built around changes stay small? | **H4:** at most 50% of the tokens of the full Room JSON, accuracy within 3 points on the 98 grounding queries, and sublinear growth with graph size. | — |

---

## 3. Method (built on `main` 3647a9d)

### M1. Clutter layer: anonymous objects in the memory
- Voxels in no object node are split into **structure** (floor, walls, large support planes, which are already fitted) and **clutter** (the rest, resting on a support).
- Each clutter cluster above a minimum size (start at 5 cm, in line with `min_added_voxels`) becomes `unknown_k`, with its size, support parent, best crop and a YOLOE embedding.
- The embedding comes from the best low-confidence YOLOE detection overlapping the cluster; it is `null` if there is none. This is the field PR #11's tool reads.
- Where: `object_fusion/postprocess.py` (after fusion), then `scene_graph/builder` for the support parent.

### M2. Vanish evidence for anonymous objects
- Add the `unknown_k` nodes to the object list that `evidence.gather` and `online/gpu_evidence.py` evaluate, and take them out of the background certifier groups.
- The same log-odds, co-visibility gate and Chow rule apply. The cost grows linearly with the number of extra nodes, against about 5 ms per keyframe today.

### M3. Keep unexplained novelty regions (appear evidence)
- In `online/observe.py`, a novelty region that no detection explains after the detector window becomes an `appeared` hypothesis, instead of being dropped.
- It records size, support, P (from the region's frame support), the keyframe that saw it best, and a YOLOE embedding of that crop if any low-confidence detection overlaps.
- `min_added_voxels` and `min_support_share` stay as noise filters.

### M4. Memory representation and promotion
- **Named nodes** keep what they have, plus P and the time last seen.
- **Hypothesis nodes:** `{id, kind: anonymous|appeared|vanished, size_m, on, P, embedding|null, guesses: [(name, score)], last_seen, crop}`.
- **Promotion:** a later detection matched to a hypothesis by `decide.py`'s association (0.3 shape + 0.7 cosine, or shape only when the embedding is `null`) turns it into a named node.
- **Saving:** through the existing change files (`save_scene_graph_changes`).
- If the 3D tracker is merged, its relocation test replaces the association here.

### M5. Change-centric compact prompt
The LLM gets three parts:
1. **Stable summary:** receptacles, each with a count of what it holds.
2. **Relevant subgraph:** top-k nodes by `get_yoloe_similarity` scores, computed *before* the LLM call, not as a tool the LLM may call. Add their parents and side relations.
3. **Change list since the last visit,** including hypotheses: "unknown ~12 cm object appeared on `shelf_1`".

Serialise one line per entry. `prompts.py` gets a rule for hypothesis entries: a possible place for a missing target, never a confirmed match.

### M6. Search policy that uses the hypotheses
- **Candidates:**
  - (a) named instances of the target class;
  - (b) hypotheses that fit the target's size (an LLM size prior per class) and score well on `get_yoloe_similarity` (a `null` score counts as neutral, not zero);
  - (c) the LLM's commonsense receptacles (rule 3).
- **Score:** P × semantic match × size fit ÷ path cost.
- **On arrival:** close-range **text-prompted** YOLOE with the target name (`yoloe_text_weights`, already in the config).
  - found: the hypothesis is promoted;
  - not found: it is marked "not the target". `object_search.mark_searched` already handles this for ids.

---

## 4. Data

| Set | Use | Status |
|---|---|---|
| Infinigen dynamic episodes | Main benchmark | 7 rendered. **Rebuild the memory, covis and DoVSG outputs with `main` 3647a9d** (Phase 0b). Render at least 24 more with varied scenes and seeds (Phase 1); the 6 living-room episodes share one scene. |
| Infinigen, perception oracle | Ground-truth instance masks in place of YOLOE, to separate perception error from method error | Masks exist |
| Infinigen, noisy depth | Ground-truth depth plus ZED-like noise σ(z) ≈ σ₀ + k z², and Depth Anything V3 depth | Write the noise model |
| Replica + Isaac Sim | Search loop (15 tasks) with scripted moves after mapping | Search loop exists |
| Replica grounding set | H4: 98 queries, plus merged scenes for scaling | Exists |
| Real: desk videos + Go2 / ZED 2i | About 10 scripted change trials | Desk videos exist |

---

## 5. Experiments (testing method)

- **E0 — Observability (H1b).** Done once on the Mask2Former benchmark: 76%. Repeat on the YOLOE rebuild with the same script, `evaluation/dynamic/eval_change_observability.py`. Its "in memory" split comes from `score_infinigen_update.py`.
- **E0b — Gap size (H1a).** From the rebuilt benchmark: the share of changed objects not in memory, and memory coverage of countable objects. Report YOLOE vs Mask2Former side by side; it is a front-end comparison too.
- **E1 — Recognition-free change detection (H2).** Run covis online with and without M1–M3 on ground-truth depth, noisy depth and Depth Anything V3 depth. Match predicted changes to ground-truth changes within 0.3 m.
- **E2 — Search after change (H3).**
  - Offline: extend `eval_object_search.py` from "verify at the old and new place" to "rank candidate places, then verify".
  - Online: the Isaac Sim search loop.
- **E3 — Prompt size and grounding (H4).** Full Room JSON vs compact JSON vs pre-filtered subgraph vs change-centric prompt. Graphs grown by merging Replica rooms. Qwen2.5-7B and Gemini 2.5 Flash.
- **E4 — Real robot.** About 10 trials on the Go2 with the ZED 2i.

---

## 6. Evaluation method

### 6.1 Metrics

| Experiment | Metrics |
|---|---|
| E0 / E0b | Share observable; share not in memory; memory coverage. Split by change type and size |
| E1 | Change recall, precision and F1; false changes per episode; recall on recognised changes (must not drop); runtime per keyframe. Split by recognised vs unrecognised and by size |
| E2 | Success rate (within 1 m and verified), path length, places visited, time to find. Split by target state: unchanged / moved-recognised / moved-unrecognised / added-unrecognised / removed |
| E3 | Tokens, grounding accuracy, latency; accuracy-vs-size curve |
| E4 | Success, time, interventions |

### 6.2 Baselines
- **B0 static:** memory never updated.
- **B1 current `main`:** covis online, detection-based additions, current search with `get_yoloe_similarity`.
- **B2 DoVSG update.**
- **B3 detection-only belief search:** O-STaR / HSGNav-style, built on B1's planner. Beliefs are updated only from recognised target and incidental detections, and the LLM ranks places. This is the main comparison.
- **B4 ours:** M1–M6.
- **Oracle:** ground-truth changes given to the memory.

### 6.3 Ablations
- Without M2.
- Without M3.
- Hypotheses in the search but not in the prompt.
- Without the size prior.
- `null` embedding vs YOLOE weak embedding on hypotheses.
- Minimum blob size: 3, 5 or 10 cm.

### 6.4 Statistics
- Success rates: McNemar's test on paired tasks.
- Continuous metrics: Wilcoxon signed-rank over episodes.
- Headline numbers: 95% bootstrap confidence intervals, with n stated.
- Each configuration is run twice. Significance tests use the varied-scene episodes only.

---

## 7. Timeline

| Phase | Dates | Work | Exit criterion |
|---|---|---|---|
| 0 | done 2026-12-16 | E0 on the Mask2Former benchmark | H1b: 76%, GO |
| 0b | Dec 17 – Dec 23 | Rebuild the 7 episodes with `main` 3647a9d (memory, covis, DoVSG, score); fix `summarize_infinigen.py` for the current JSON; E0b and E0 again | H1a and H1b decided with YOLOE |
| 1 | Dec 24 – Jan 10 | Render at least 24 more episodes with varied scenes; baselines B0–B2; noisy-depth variant | Baseline table |
| 2 | Jan 11 – Feb 7 | M1, M2, M3 in the online engine; E1 | H2 decided |
| 3 | Feb 8 – Mar 7 | M4, M5, M6; B3; E2 offline; E3 | H3 (offline) and H4 decided |
| 4 | Mar 8 – Apr 4 | E2 in Isaac Sim; E4 on the real Go2; ablations | Final numbers |
| 5 | Apr 5 – Apr 27 | Paper and final report | Final evaluation on Apr 27 |

**Venue:** RA-L (rolling submission). IROS 2027's early-March deadline falls before Phase 4.

### Suggested ownership
- **Malshan (dynamic changes):** M1–M3, E1.
- **Piumal (3D tracker):** M4 promotion; tracker merge, optional for this plan.
- **Rivindu (search, Isaac Sim):** M6, E2, B3.
- **Rashmika (relations, planner, Infinigen):** M5, E3, Phase 0b rebuild, episode generation, E0/E0b.

---

## 8. Risks and mitigations

| Risk | Effect | Mitigation |
|---|---|---|
| YOLOE recognises most changes in simulation (H1a fails) | Small gain on Infinigen | Phase 0b measures it in week 1. Re-weight to noisy depth, the real robot and harder scenes (clutter, small objects); plan B |
| Depth noise on the ZED 2i and Depth Anything V3 makes false blobs | False changes | Existing σ(z) residual model, persistence over frames, `min_added_voxels`, noisy-depth variant in E1 |
| Occlusion read as removal | False vanish | The co-visibility gate and Chow rule apply to anonymous nodes too |
| Clutter clusters break into pieces or merge | Wrong hypothesis count | Perception oracle first; minimum size; merge by support |
| Extra nodes slow the online engine | Live mode falls behind | Measure in E1 (target: under 10 ms per keyframe added); cap the number of anonymous nodes per support |
| Tracker not merged in time | Weaker promotion | M4 uses `decide.py` association, so it does not depend on the tracker |
| B3 seen as a straw man | Weak claim | Base it on O-STaR's published description; release the code |
| Shared GPU server time | Phase 0b and 1 slip | Run the rebuilds off-hours; one GPU per episode |

---

## 9. Plan B
If H1a or H1b fails, keep every YOLOE detection below threshold as a hypothesis node (recall-oriented weak nodes). The M4–M6 representation, prompt and search apply unchanged; only the source of the hypotheses changes.

## 10. What counts as a result
- **Minimum:** H1a and H1b hold with YOLOE; H2 holds in simulation; H3 holds offline on 30 or more episodes against B1 and B3.
- **Full:** the above, plus H3 in Isaac Sim, H4, and at least 10 real Go2 trials.

---

## 12. Implementation status (branch `feat/unrecognised-changes`)

| Part | Where | State |
|---|---|---|
| M1 anonymous objects | `dynamic_updates/covis_gate/hypotheses.py` `clutter_clusters()` | Background voxels on a 2 cm grid. Floor band, ceiling, and walls (vertical RANSAC planes that are at least 0.6 m² covered, 1.2 m tall and 20% filled) are removed. Groups are linked at 4 cm. A group over 1.6 m loses its biggest plane, one at a time (shelf boards, table tops), and is grouped again. Thin pieces flat on a wall are dropped. Support is the named object just below. |
| M2 vanish evidence | `run_covis_update.py` step 4b | The anonymous objects run through the same `evidence.gather` → `beliefs` → `chow_labels` as named ones, with the rest of the background as certifier, prior P 0.5. Absent → `vanished`. |
| Vanished regions | `hypotheses.vanished_regions()` | Background voxels inside anonymous objects that the new visit saw through, in at least `hyp_vanish_min_frames` frames (3; v6 uses 4) and at least 70% of their hit + through frames. Grouped at 4 cm, at least 8 cells. Needs a tolerance that suits the depth (results log, 2026-12-17). |
| M3 appeared | `run_covis_update.py` step 6b, `hypotheses.unexplained_regions()` | `targeted.novel_regions` runs again with denser settings (60k points per frame, every 2nd evidence frame, 25 cells). A region that the new video's detections explain for less than 30% of its points within 5 cm becomes `appeared`. |
| Output | `outputs/scene_graphs/<scene>_hypotheses.json` | Turned on with `--set hypotheses=true`, off by default. The graph itself is unchanged. |
| M4 memory, M5 prompt, M6 ranking | `task_planning/hypothesis_memory.py`, `planner.plan(hypotheses=, compact_relevant=)`, prompt rule 8 | Only `appeared` hypotheses become planner nodes. All anonymous ones would make the room JSON ~14x longer, so they stay for the ranking. Ranking score = P x semantic x size fit x receptacle bonus x kind weight (appeared 1, anonymous 0.25). An appeared region's size is a lower bound. A named candidate at a vanished place that covis did not see this visit is searched last (`vanished=`, `fresh=`). |
| Evaluation | `evaluation/dynamic/score_hypotheses.py` (E1; changes made during the memory recording reported apart), `diagnose_false_hypotheses.py`, `diagnose_missed_vanish.py`, `measure_depth_noise.py` (depth error budget), `run_hypotheses_benchmark.sh`, `eval_search_ranking.py` (E2 offline, no LLM), `eval_prompt_size.py` (H4 size), `probe_clutter_layer.py` (M1 coverage, CPU) | Unit tests: `tests/unit/test_covis_hypotheses.py`, `tests/unit/test_hypothesis_memory.py`. |

Not done yet: M2/M3 in the online engine; YOLOE embeddings for appeared regions, taken from the best frame's crop; close-range verification (M6, step 2); grounding accuracy with the LLM (H4, accuracy half); search in Isaac Sim (E3). DoVSG (`update_scene_graph.py`) fails on main with a YOLOE-space config ("needs a detector that returns YOLOE embeddings"), so baseline B1 has no numbers on the YOLOE benchmark yet.

---

## 11. Results log

### Phase 0, E0 observability on the Mask2Former benchmark (2026-12-16): H1b holds, GO
Script: `evaluation/dynamic/eval_change_observability.py`. Output: `results/change_observability/report.md` (server: `~/SceneGraphNav/results/change_observability/`). Ground-truth depth, so an upper bound. **The memory graphs are from `bench_code` @ `59b8180` (Mask2Former, CLIP), not `main`.**

| Group | n | Seen clearly before the change | Observable |
|---|---:|---:|---:|
| Not in memory | 25 | 23 (92%) | **19 (76%)** |
| In memory | 8 | 8 (100%) | 6 (75%) |

- 23 of 25 missed objects were in clear view in the memory video, so the loss is in naming and fusion.
- Under 15 cm: 9 of 12 observable.
- 5 of the 6 unobservable cases are in `house_s7003_ep000`, where the second camera pass never returned.
- The 6 `living_room_s0` episodes share one scene (`side_table_54` appears 5 times). These cases are not independent.

### Phase 0b, benchmark rebuilt on `main` 3647a9d with YOLOE (2026-12-16)
Server: `/mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark_main3647/` (7 episodes, ground-truth depth and poses). DoVSG failed on every episode (see §12), so only covis was scored.

- **H1a holds:** 16 of the 33 changed objects (48%) are not in the YOLOE memory. The threshold is at least 30%. With Mask2Former it was 25 of 33.
- **H1b holds:** 11 of those 16 (69%) are observable (E0, `change_observability/report.md`). But the new place is seen after the change for only 5 of 16 (31%).

### Phase 1, E1 change hypotheses on 7 episodes (2026-12-16): H2 not met yet
`covishyp_summary.md`, default settings.

| Changed objects | n | Hypotheses caught | Named covis right | Named or hypotheses |
|---|---:|---:|---:|---:|
| Not in memory | 16 | 1 (6%) | 0 | 1 (6%) |
| In memory | 16 | 4 (25%) | 6 (38%) | 10 (62%) |
| All | 32 | 5 (16%) | 6 (19%) | 11 (34%) |

- **False changes:** 29 over 7 episodes (4.1 per episode); precision 6 of 35. **25 of the 29 come from `house_s7003_ep000`**, a multi-room house: 24 appeared regions, 0.3 to 1.0 m in size, mostly where the memory pass never looked. The living-room episodes have 0 to 2 false changes each (4 in total over 6).
- **Recall on unnamed objects is 1 of 16.** 12 of the 16 are under 15 cm. Their new place is rarely seen, and the 25-cell (2 cm) appeared threshold is a whole small object.
- **Where the hypotheses help today:** objects the graph holds whose move the named path got wrong (removed and not re-found). They lift the in-memory row from 38% to 62%.
- **M1 coverage:** 310 of 607 countable objects the memory does not hold (51%) have an anonymous object nearby.

Next fixes:
1. Count new geometry only in space the memory had observed: drop regions in voxels the memory never saw free or occupied. This targets the house false changes.
2. Lower the appeared threshold for regions on a support surface, and check E0's "new place seen" cases one by one.
3. Find out why vanish catches 1 of 16 not-in-memory removals: is it coverage or belief?

### Phase 1, E2 offline search ranking (2026-12-16)
28 moved or added targets; no LLM, no similarity. `search_ranking.md`.

| Ranking | Found within 3 | Found within 10 |
|---|---:|---:|
| Named objects only | 3 (11%) | 5 (18%) |
| + hypotheses | 7 (25%) | 8 (29%) |

H3's direction holds offline: +14 points within 3. This is not the full H3 test (that needs Isaac Sim and the planner).

### Phase 1, H4 prompt size (episode 1)
| Prompt | Tokens |
|---|---:|
| Room JSON | 622 |
| + all anonymous nodes | 8645 |
| + appeared nodes only (planner default) | 729 |
| Compact, 10 relevant + changes | 181 |

The accuracy half of H4 still needs LLM runs.

### Phase 1, the three fixes on 7 episodes (2026-12-16)
- `v2`: fix 1. An appeared region needs at least half its points seen through by a memory frame (`hyp_seen_free_share` 0.5).
- `v2s`: fix 1 and fix 2 (`hyp_novel_min_voxels` 12 instead of 25).
- Both runs carry the fix 3 diagnosis.

| Run | Unnamed objects caught | All caught (named or hypotheses) | False changes per episode | E2 found within 3 |
|---|---:|---:|---:|---:|
| v1 (before) | 1/16 | 11/32 | 4.1 | 7/28 |
| v2 | 1/16 | 11/32 | **1.4** | 7/28 |
| v2s | 2/16 | 12/32 | 2.3 | 8/28 |

- **Fix 1 works:** false changes fall from 29 to 10 with no recall lost. The house episode falls from 25 to 6. `v2` (25 cells) stays the default.
- **Fix 2:** gains one 15–40 cm object and costs 6 false changes. Not worth it alone.
- **Fix 3 finds the real bottleneck:** of the 16 unnamed objects that left their place, 10 had an anonymous object at the old place, so coverage is 62%. Its decision was present 7 times, deferred 3 times and absent 0 times. The anonymous groups (median ~0.4 m) are bigger than the small objects (12 of 16 under 15 cm). A cup leaving a shelf group barely moves the group's belief.

**Next:** vanished *regions*, the mirror of appeared regions. Cluster the background voxels that the new visit saw through, whichever group they belong to, and keep a cluster seen through in at least 3 frames as `vanished`. This tests what changed at voxel scale, not at group scale.

### Phase 1, vanished regions and the depth tolerance (2026-12-17)
- **Vanished regions:** background voxels inside anonymous objects that the new visit saw through, in at least 3 frames and at least 70% of their hit + through frames, grouped at 4 cm, at least 8 cells (`hypotheses.vanished_regions`, on by default).
- **v4:** fix 1 and vanished regions.
- **v5:** v4 with the evidence tolerance suited to ground-truth depth: `sigma_k1=0.01 sigma_k2=0.002`, so 2σ is ~3.4 cm at 1 m. The default is 0.06 / 0.01, ~15% of the distance.

| Run | Unnamed objects caught | All 32 caught (hypotheses or named) | False changes per episode (house; living rooms) | E2 within 3 |
|---|---:|---:|---:|---:|
| v2 | 1/16 | 11/32 | 1.4 (6; 0.7) | 7/28 |
| v4 | 2/16 | 14/32 | 12.6 (52; 6.0) | 7/28 |
| **v5** | **10/16 (62%)** | **22/32 (69%)** | 5.1 (16; 3.3) | 7/28 |

Under 15 cm, v5 catches 8 of 12 (v2: 0 of 12).

- **Why v4 missed them** (`diagnose_missed_vanish.py`): the memory voxels at a missed object's old place had a median of 0 see-through frames. At the default tolerance, 2σ at 2 m is ~33 cm. A 13 cm decoration taken off a shelf leaves the shelf back ~13 cm behind its old surface, so the new depth reads as a *hit*. **Objects thinner than ~15% of the viewing distance cannot produce absence evidence in covis as configured.** This holds for named objects as well.
- **The remaining unnamed misses:** 4 old places were never in view in the new visit (all counts 0), and 2 more were only seen occluded. No evidence model fixes these; they need the robot to look (M6, active search).
- **Before H2 holds in full:**
  - False changes are 5.1 per episode against a target of at most 1. 16 come from the house episode, and episodes 2 and 4 have 7 and 8.
  - These numbers use ground-truth depth. The ZED 2i's error decides the real tolerance (E0 depth-noise study, Phase 2).
- The "named covis" column is still the plain run at the default tolerance. The named path at the tight tolerance has not been scored yet.

### Phase 1, false changes, depth error and vanished places in the search (2026-12-17)
**Scorer correction: most "false" changes were real.** Each memory recording spans several world states: the house memory covers frames 0–802 (states 0–7), and each living-room memory frames 0–448. A table pushed or taken away *during* the memory recording leaves a stale copy in the memory map, and the new visit rightly sees through it. The scorer compared only against the memory's last state, so it called these false. `score_hypotheses.py` now reports them separately: they are not false and they do not count toward recall. `diagnose_false_hypotheses.py` lists what each false change sits on.

| Run | Unnamed caught | All 32 caught | False per episode (house; living rooms) | At a change during the memory recording |
|---|---:|---:|---:|---:|
| v2, re-scored | 1/16 | 11/32 | 0.4 | 7 |
| v4, re-scored | 2/16 | 14/32 | 9.7 | 20 |
| v5, re-scored | 10/16 | 22/32 | 1.6 (6; 0.8) | 25 |
| **v6** = v5 + `hyp_vanish_min_frames=4` | **10/16** | 21/32 | **1.1 (5; 0.5)** | 19 |

- **v6:** every true vanished catch in v5 had at least 4 see-through frames, and 3 of the 9 false vanished regions had exactly 3. Raising the minimum to 4 frames removes those and keeps every unnamed catch, but loses one in-memory catch. **This threshold was chosen on these same 7 episodes, so v6 is tuned on the test set.** It needs confirming on episodes not used for tuning.
- **What the 8 left in v6 sit on:**
  - 2 are 0.3–0.6 m from the house table that was pushed during the memory recording, so they are probably more of its stale copy.
  - 2 are at a house doorway, and 2 sit high on walls (1.6–1.9 m) with nothing near: probably windows or doors.
  - 2 are at lamps whose light was switched on or off (desk lamp 32; lamp 30). The renderer may change depth when a light is toggled.
- **H2 status (ground-truth depth):**
  - Recall: 10 of 16 (62%), target at least 50%. Met.
  - False changes: 1.1 per episode, target at most 1. Just over overall; met in the six living rooms (0.5).

**Depth error budget** (`measure_depth_noise.py`, on `go2_room_0_20261202`):
- That recording turned out to be simulated. It is a rendered Replica-style room with ZED topic names; the intrinsics are exactly 448 / 640 / 360 and the depth is perfect. So **the real ZED 2i's error is still unmeasured**; that needs a real recording of a static scene.
- It does separate the pipeline's error sources: Depth Anything 3 (DA3) on the RGB, and DROID-SLAM poses. The Go2 runs used ZED depth (`go2_room_0_20261202`) and DA3 (`_slam`), although `capture.json` names DA3 for both.
- σ below is the core spread (1.4826 MAD) of the static two-view residual. The two views are at least 15 frames apart and moved at least 0.2 m or 10°.

| Depth + poses | 2σ at 1 m | 2 m | 3 m | Through rate at 0.75–1.25 m, default σ |
|---|---:|---:|---:|---:|
| Perfect depth + perfect poses | ~1 cm | ~1 cm | ~1 cm | 0.5% |
| Perfect depth + DROID-SLAM | 7 cm | 13 cm | 18 cm | 2.2% |
| DA3 + perfect poses | 22 cm | 44 cm | 65 cm | 9.7% |
| DA3 + DROID-SLAM (the configured pipeline) | 29 cm | 58 cm | 86 cm | 9.9% |
| covis default σ | 15 cm | 33 cm | 55 cm | — |

DA3 against ZED depth in the same frame, after one scale per frame: 68% of pixels are within 6–12% relative error, and the median bias swings from +6% (under 0.75 m) to −13% (around 2 m).

**Recall against tolerance** (v6 settings; ground-truth depth, so the false rates are optimistic):

| Run | σ | 2σ at 2 m | Unnamed caught | Under 15 cm | All 32 caught | False per episode |
|---|---|---:|---:|---:|---:|---:|
| v6 | 0.01 z + 0.002 z² | 7 cm | 10/16 | 8/12 | 21/32 | 1.1 |
| v7 | 0.03 z (perfect depth + SLAM poses) | 13 cm | 6/16 | 4/12 | 17/32 | 1.4 |
| v8 | 0.107 z (DA3 level) | 44 cm | 1/16 | 0/12 | 11/32 | 7.4* |

\*v8 has more false changes than v7, which a wider tolerance should not cause. They are mostly house vanished regions with 4–9 frames of see-through evidence. The cause is not yet known; one guess is that the covis pose refinement also uses σ.

**Conclusions:**
- **With DA3 depth, covis cannot see small things leave**, named or unnamed: DA3's error is larger than covis's default tolerance.
- The recognition-free result needs metric stereo depth (the ZED's own) and good poses.
- Pose error alone, at SLAM quality, already halves recall of small objects.
- The robot pipeline should feed covis ZED depth. Measuring the real ZED 2i's error on a static scene, at a few distances, is now the deciding experiment.

**Vanished places in the search** (`rank_candidates(vanished=, fresh=)`):
- A named candidate within max(0.3 m, half the region's size) of a vanished place has its score multiplied by that place's P, so it is searched last.
- First version: E2 within 3 fell from 7 to 4 of 28. The demoted lamp was the target itself: pushed 0.3 m, and covis had already moved it to where it saw it.
- With objects that covis saw this visit exempted (present or moved, from `<scene>_dynamism.json`), E2 is unchanged at 7/28 (v5 and v6). No candidate is demoted, because the stale named candidates that remain (a vase, a laptop) were never re-observed.
- So it is neutral on this benchmark. It only matters when a vanished place lies under a stale named object that covis did not already handle.

### Phase 1, H4 grounding with a local LLM (2026-12-17): H4 met, with a caveat
`evaluation/grounding/ground_3rscan.py`, Qwen2.5-7B-instruct through Ollama, the 98 Replica grounding queries. McNemar is exact and paired against the full Room JSON with relations.

| Prompt | Accuracy | Median tokens | McNemar p vs full |
|---|---:|---:|---:|
| Names only | 30% | — | — |
| Full Room JSON + relations | 51% | 770 | — |
| Compact, top-10 by YOLOE relevance (v2) | 49% | 199 (26%) | 0.832 |
| Compact, every object (v2) | 49% | 329 | 0.815 |
| Compact v1 (no support class, no "holds") | 42% / 47% | — | — |

- **Growth** (`prompt_growth.py`, 1–32 merged scans, tokens = a·objects^b): full b = 1.02, compact-all b = 1.04, compact top-k b = 0.39. At 467 objects: 750 against 19,257 tokens (4%).
- **Caveat:** the v2 format (support class, and what an object holds) was written after seeing v1's 42%. It needs a held-out query split and a second LLM.

### Phase 1, H3 in Isaac Sim, first layout: three covis fixes (2026-12-17)
Setup in `evaluation/dynamic/h3_isaac_trials.py`: Replica room_0, YOLOE memory `room0_yoloe_memory`; the basket, pot, candle (unrecognised) and vase (recognised) moved per layout, plus an unmoved chair; one new visit (exploration), covis + hypotheses, then `sim_go_to.sh --search 5 --nav2` with and without `TASK_HYPOTHESES`; LLM Qwen2.5-7B.

Layout 0 found three faults, now fixed:
- **No floor space read as "seen empty".** `seen_free_share` used `edge_free_mask`, which drops slanted surfaces. From the Go2's 0.5 m camera the floor beyond ~1 m has a 5×5 depth spread of ~7%, so it was all dropped and nothing placed on the floor could become "appeared". Now `hypotheses.through_depth`: every valid pixel, with the nearest depth of its 5×5 window (a flying pixel cannot fake "seen through"). room_0 floor cells seen empty: 4 → 191 of 665 (`memory_seen_floor.py`).
- **A dismissed detection hid new geometry.** The candle, detected with the floor around it as "wood duck" (0.9 m wide), was dismissed as "in the memory map already" yet still counted as explaining its new geometry. Now only new-video objects the update keeps explain a region.
- **Every region's fate is recorded** (`novel_detail` in `<scene>_hypotheses.json`: explained, memory never saw it, kept).
- With the fixes, layout 0's vase and candle become "appeared" hypotheses 0.11 m and 0.05 m from their true places. The basket sat where the memory never looked (behind the stool), which is correctly not a change. Targets are now placed only in cells the memory saw empty.
- **Infinigen re-check (v9 = v6 settings + these fixes):** identical to v6 (21/32 caught, 10/16 unnamed, 1.1 false per episode). The fixes add no false changes.

Harness fixes: the planner gives the Ollama client no tools (it wrote tool calls as text) and asks once more on an unusable answer; a hypothesis chosen as the receptacle no longer crashes `plan()`; the Go2 wedged itself against the couch for good, so every search now starts from a fresh sim (`docker restart`, objects placed again, the Go2 at its spawn). H3 results: pending (4 layouts running; 10–12 are needed for the paired test).

### Real ZED 2i depth error (2026-12-22): the sensor fits, the robot's poses do not
`measure_depth_noise.py --raw run_2 explore_6 explore_7 explore_9 explore_11 --pairs 30` on the real Go2 recordings
(server: `/mnt/ravindu/rvk_HDD/Ravindu/go2_data`), 142 of 150 pairs aligned. 2 sigma of the core spread:

| Depth + poses | 1 m | 2 m | 3 m |
|---|---:|---:|---:|
| ZED 2i, robot poses (slam_toolbox + TF) | 15 cm | 24 cm | 27 cm |
| ZED 2i, each pair aligned by ICP | 1.6 cm | 5.4 cm | 10.4 cm |
| covis default tolerance | 15 cm | 33 cm | 55 cm |
| v5/v6 tolerance | 3.4 cm | 6.6 cm | 10.6 cm |

- Known-answer control, simulated layout 1 recording: 0.3 / 0.4 cm at 1 / 2 m after alignment.
- Median pose correction 7-16 cm per recording: **the pose error decides what covis can see on the robot**. covis's pose
  refinement has to be on, and checked, for the v5/v6 tolerance.
- The aligned row is a lower bound (ICP minimises the same residual). 8-13% of aligned points at 0.75-3.5 m still read
  THROUGH under the v5 tolerance. Next: false changes on two real recordings of one unchanged room.

### H3 layouts 0-3 looked at again (2026-12-22): not a test of the hypotheses yet
- 0 of 6 unrecognised targets found, with and without hypotheses. Layouts 2 and 3 have no searches (grey camera).
- Layout 0's new visit kept 12 frames (layout 1: ~200), so it could show almost nothing.
- Two of six targets had an appeared region within 0.3 m, and neither search got there: one lost to a grey camera, one
  out of time at place 4, with the region still unvisited.
- Both "vase" successes of layout 1 were the plant stand (0.03 m from it, 0.9 m from the vase).

Driver changes: a visit needs `--min_frames` (60) or is explored again; lost searches are repeated and not recorded;
finds are scored by the nearest object (`judge()`, `--rejudge` for old results); requests by appearance (basket, ceramic
jar, bird figurine; both stools as the recognised target); a free-space check. Planner: without a place for the target in
the memory, appeared regions come before guessed furniture (`TASK_HYP_FIRST=0` for the old order, condition `hyp_llm`).

**The planner prompt changed with the merge of `perf/realtime-update`** (scores in the prompt instead of a tool, a MATCHES
line), so the H4 grounding numbers above belong to the old prompt and have to be measured again.

### A second detector for checking the target (2026-12-22): Grounding DINO does not help

`evaluation/dynamic/eval_verifier.py` on the new visit of h3L1 (every 3rd frame, 69 frames, one layout). Frames with the
target in view where it was found within 0.35 m, and frames with a detection more than 0.7 m from it:

| Target | YOLOE >= 0.5 | false | Grounding DINO >= 0.4 | false |
|---|---:|---:|---:|---:|
| basket | 0/7 | 0/69 | 3/7 | 4/69 |
| ceramic jar | 0/1 | 2/69 | 1/1 | 52/69 |
| bird figurine | 1/6 | 3/69 | 3/6 | 29/69 |
| vase | 8/13 | 22/69 | 6/13 | 18/69 |
| chair | 11/12 | 10/69 | 10/12 | 24/69 |
| stool | 10/16 | 12/69 | 11/16 | 10/69 |

Knowing the place does not rescue it: its best score at the basket is 0.48 and at a book 0.47, and five other objects
outscore the jar for "ceramic jar". Not added to the search. YOLOE itself hardly confirms the three unrecognised
targets, so H3 searches for them can reach the right place and still not report the target: count "reached the
target's place" next to "reported it".

### H4 with the current planner prompt (2026-12-22)

Same 98 queries, same model (Qwen2.5-7B, temperature 0). The old numbers (51% / 49%) scored the id in CALL. The current
prompt puts the object itself on a MATCHES line and CALL may name its furniture, so CALL alone now undercounts: full 43%,
compact top-10 34% (chance 45%). By MATCHES (exactly the target): names 36%, full 58%, compact top-10 60% (p 0.85),
compact all 59%, at 194 against 761 median tokens. On 25 queries not used before (`--alternates`): 68% / 76% (p 0.63).
The MATCHES score was added after the CALL score was seen; report both. The robot uses MATCHES only when CALL is among
its ids (`planner.parse_matches`), so the MATCHES score is what the model identifies, not yet what the robot does: when
the two lines differ the planner now loses a correct object. Worth fixing before the trials' planner is frozen.

### False changes in a room assumed unchanged, real Go2 (2026-12-22): not solved

explore_7 and explore_9 (ZED 2i), each split in two: first half memory, second half new visit. We take it that nothing was
moved between the halves (not checked in the video; people are in some frames). Default depth tolerance unless said.

| Setup (explore_9) | new frames usable | appeared | vanished |
|---|---:|---:|---:|
| visual relocalisation (default) | 46/57 | 6 | 23 |
| robot's poses (`reloc=map_frame`) | 37/57 | 0 | 29 |
| + each new frame aligned (`frame_icp=true`) | 56/57 | 1 | 23 |
| + memory aligned too (`scripts/align_visit_poses.py`) | 51/57 | 7 | 47 |
| robot's poses, tight tolerance (sigma_k1 0.01, k2 0.002) | 37/57 | 0 | 81 |
| tight tolerance + each new frame aligned | 56/57 | 1 | 89 |

explore_7: the default defers the visit (10% inliers); with memory and new frames aligned 55/60 usable, 0 appeared, 15
vanished, no named object removed. Its other setups were not run.

- "Appeared" is nearly solved by aligning each new frame (0 to 1 per visit). "Vanished" is not: 15 to 47, against 1.1
  false changes of both kinds per episode in simulation.
- Doubled surfaces in the memory are not the whole cause: aligning the memory made explore_9 worse (and removed door_0
  and mirror_0). Many false regions are slabs under 5 cm thick (16 of 23 in the third row).
- Two recordings are too few to choose settings on. Next: recordings with a known unchanged and a known changed visit,
  localised in one saved map; then a joint pose graph over both visits, or vanished regions confirmed from several
  directions.

### The new target check on the saved looks of h3bL0 (2026-12-30)

`evaluation/dynamic/replay_looks.py`: no simulator. The trial kept every 20th RGB frame and deleted the depth of nearly every
look, so depth is rendered from the layout's exploration scan (against the looks that kept depth: median error 8.5 cm, 54% of
pixels within 10 cm). The old check replayed finds 26 of the 55 places written at the time, so this compares old and new on
the same input; it does not repeat the trial. 44 looks, each scored for all three targets:

| Target | old: right / wrong | new: right / wrong | new: waits (seen away from the regions) |
|---|---:|---:|---:|
| basket | 1 / 2 | 1 / 0 | 3 |
| ceramic jar | 0 / 12 | 1 / 0 | 17 |
| bird figurine | 7 / 4 | 7 / 0 | 4 |

- The wrong bird figurine of 23 December, 5.6 m away, is no longer accepted.
- The jar's own look is not refused for `vase_0` any more, but it is not accepted either: its name rarely scores 0.5.
- Accepted at the right / a wrong region with a lower name threshold at regions only (2 frames, within 3 m):

| | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 |
|---|---:|---:|---:|---:|---:|
| ceramic jar | 1/0 | 2/0 | 7/0 | 9/0 | 11/0 |
| bird figurine | 7/0 | 8/0 | 9/0 | 9/2 | 10/3 |
| basket | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 |

  The exploration's frames (real depth) also give no wrong region at 0.3. One layout, used to pick the value: confirm on another.
- The basket has a usable close view of its region in one look only, and no name score there; from 3.2 m it does score.
- Planner (Qwen2.5-7B, new code): all three go to the regions first. The right one is 3rd for the basket, 2nd for the jar and
  1st for the figurine. The known stool and chair keep their places.

### What the false "vanished" regions on the real Go2 are (2026-12-30)

`diagnose_real_vanish.py` (evidence recomputed, 100% of the votes equal to the stored ones) and `check_visit_poses.py` on
explore_9 (third row above, 23 regions) and explore_7 (15). Labels, made by Claude from pictures and not yet checked by a
person: `evaluation/dynamic/real_vanish_labels_2026-12-30.json`.

| Cause | explore_9 | explore_7 | all 38 |
|---|---:|---:|---:|
| shifted, seen beside its object at another depth | 11 | 3 | 14 |
| shifted along a surface, other colour there (`colour_refine`) | 2 | 10 | 12 |
| window: unreliable depth, and shifted | 7 | 0 | 7 |
| a person who moved | 3 | 2 | 5 |

- **The visits are still misaligned.** Against poses from image features, the frames are off by a median of 11 cm (explore_9)
  and 28 cm (explore_7) after `frame_icp`; 21 and 29 cm with the robot's own poses. ICP reports 91-95% fit all the same: it
  probably slides along flat walls and floor (not tested).
- **Better frame poses alone do not fix it.** On the same frames, feature poses give 7 regions against 7, and 22 against 14.
  The reason is not known; the memory's own frames also see through many of these voxels, so its poses may be off too.
- **Colour votes:** without them 13 regions become 5 (explore_7) and 19 become 15 (explore_9).
- **Both rules at the measured error** (no colour votes, and no see-through when the surface is still there within 11 / 28 cm):
  3 of the 38 keep any voxel, two of them a person's leg. This counts only the existing regions, and so wide a window also
  hides real removals of small things. Its cost in recall is not measured.
- A 5 cm window, as planned for B2, is too small for these visits.
- "Thin" describes most regions but was not a cause of its own. A chair (two regions) and shoes (one) may really have moved.

### Fewer false "vanished" regions: corrected poses, margin, region rules (2026-12-30)

**Poses.** The memory's own frames disagreed too (7 cm on explore_9, 15-33 cm on explore_7). `joint_poses.py` fixes the memory
from its own frames first, then the new visit against it. Error of new frames against the memory, on pairs left out of the
solution: 12.3 -> 2.5 cm (explore_9), 22.5 -> 3.3 cm (explore_7). This is an offline step; it does not run on the robot yet.

**Rules added** (all off by default):
- `pose_err_m`: no see-through vote when the surface is still there within this margin. `pose_err_auto` measures it per visit
  (median), `pose_err_scale` multiplies it.
- `hyp_vanish_colour=false`: a colour difference alone does not make a region vanish.
- `hyp_memory_share=0.85`: a voxel counts only if the memory's own frames agree on it.
- `hyp_drop_people`, `hyp_people_halo_m=0.05`: people in the memory, and voxels this close to them, are left out.
- `hyp_absent_min_voxels=25`: an unnamed object is "gone" only with this many judged voxels.

| Settings | explore_9 regions | explore_7 regions | simulation: unnamed found | in memory | false |
|---|---:|---:|---:|---:|---:|
| before (v9; robot's poses + `frame_icp`) | 23 | 15 | 10/16 | 11/16 | 8 |
| corrected poses only | 35 | 20 | - | - | - |
| + 3 cm margin | 28 | 17 | 8/16 | 11/16 | 5 |
| + 5 cm margin | 24 | 11 | 7/16 | 11/16 | 5 |
| 3 cm + rules, without the 25-voxel rule and halo | 12 | 7 | 8/16 | 11/16 | 3 |
| 5 cm + rules, without the 25-voxel rule and halo | 11 | 4 | 6/16 | 11/16 | 3 |
| 3 cm + all rules | 8 | 3 | 8/16 | 11/16 | 3 |
| 5 cm + all rules | 6 | 2 | - | - | - |
| **3 x measured error (4.2-5.4 cm) + all rules** | **6** | **2** | **10/16** | **11/16** | **3** |

- The simulated rows above leave the people rules out and keep the default `frame_icp`; the real rows use corrected poses and
  `frame_icp=false`. For the last row the episodes were run again with exactly the real visits' settings: the same 10/16, 11/16
  and 3 false.
- **Not every region is false.** From pictures (judged by Claude, to be checked by a person): in explore_7 one is a laptop that
  was on the floor and is gone; in explore_9 four are a blue mattress that sagged in the first half and stood up in the
  second. That leaves about 1 and 2 false or unclear. The earlier labels called these regions false, so the "before" counts
  hold some real changes too.
- **A 15 cm halo around people removed the laptop**; that is why it is 5 cm.
- **Limits.** The rules, their values and the scale of 3 were chosen on these two visits and these seven episodes. The result
  needs new recordings. In simulation the poses are nearly exact, so the margin there is almost zero: the table does not
  show recall under real pose error (that is E-pose).
- Tried, no use: frame blur to pick out bad frames; a tight frame ICP after the correction (24 -> 22, 11 -> 11).

### Search trial, layout h3cL1, old target check (2026-12-30)

`SEARCH_REGION_PROB=0.3`, conditions `hyp` (regions) and `named` (no regions):

| Target | `hyp` | `named` |
|---|---|---|
| basket (unnamed) | not found | not found |
| ceramic jar (unnamed) | wrong object (the vase) | wrong object |
| bird figurine (unnamed) | found, 2.7 m | found, 26.0 m |
| stool | found, 3.3 m | not found |
| chair (unchanged) | found, 6.6 m | found, 6.0 m |

- Unnamed targets: 1 of 3 with and without regions. No gain in finds here, a shorter path for the figurine.
- **Only the figurine's and the basket's places became regions,** not the jar's.
- **The basket cannot be recognised in this simulator:** its mesh is broken and dark. Best YOLOE score 0.012; a second model did
  not call it a basket in any of 106 views. It stays in the counts.
- **The name limit of 0.3 at regions fails** on h3L0 and h3L1 (few more right, more wrong), so it stays off by default.

**New target check:** YOLOE name >= 0.3 *and* DFN5B CLIP ViT-H >= 0.5 on a 50 cm crop (`--second_model`). On three older layouts
(looks right / wrong): bird figurine 40/13 against 33/16, jar 4/0 against 1/0. Chosen on those layouts. On the nine exploration
recordings of h3cL1, not used to choose it: figurine 2 right, 0 wrong (old check 2 and 1); jar 0 right, 0 wrong (old 0 and 1).
So it removes wrong finds; it does not find more there. It adds about 20 s per look, and is not tested on the Jetson.

### Search trial, layout h3cL1 again, new target check (2026-12-30)

Same layout, graph and exploration grid as above; `SEARCH_REGION_PROB=0.3` and `SEARCH_SECOND_MODEL` = DFN5B CLIP ViT-H.
One run per cell.

| Target | `hyp`, old check | `hyp`, new check | `named`, old | `named`, new |
|---|---|---|---|---|
| basket (unnamed) | no | no | no | no |
| ceramic jar (unnamed) | wrong (vase) | wrong (vase) | wrong (book) | no, 30 min limit |
| bird figurine (unnamed) | yes, 2.7 m | yes, 3.6 m | yes, 26.0 m | yes, 12.1 m |
| stool | yes, 3.3 m | yes, 14.4 m | no (wrong place) | yes, 6.6 m |
| chair (unchanged) | yes, 6.6 m | yes, 7.4 m | yes, 6.0 m | yes, 7.7 m |

- **The new check does not raise the number of unnamed targets found:** 1 of 3 in every column. The aim (3 of 6, and more with
  regions than without) is not met on this layout.
- **Runs differ by chance.** The second model is asked only for targets the memory does not name. It was never asked for the
  stool or chair, yet the stool went from "no" to "yes" without regions and from 3.3 to 14.4 m with them. One run per cell
  cannot show small differences.
- **The jar is hidden and ambiguous.** It stands behind the arm of a white sofa: of this trial's 16 looks that pointed at it
  from within 2.2 m, 5 show it (all searches, not only the jar's). The moved vase is a round clay-coloured pot and fits "ceramic jar"; the second model accepts it (4 of 8 crops
  passed). For the test layouts, choose targets that nothing else fits, before any run. These rows stay as they are.
- `appeared_1` and `appeared_3` are both the figurine: a search spent two of its five places on them. Fixed after this trial
  (`same_place` in `sim_go_to.sh`), not yet run in the simulator.
- The second model costs about 20 s per look, which counts towards the 30-minute limit.
- **Standing where the target can be seen** (plan step A4, `NAV2_LOOK_SIGHT=1`, off by default): the goal picker only looked for
  room to turn. Now a goal with something of the map in the way gives way to the nearest one with a free line. Checked on the
  16 looks above: free line for 4 of the 5 that show the jar and for 4 of the 11 that do not. The map has no heights, so it
  misses some. On this layout it changes the ring goal for the basket, not for the jar. Not yet run in the simulator.

### Search trial, new layout h3eL2 (2026-12-31)

Same code and settings as h3cL1's second trial; 30-minute limit per search.

| Target | `hyp` | `named` |
|---|---|---|
| basket (unnamed) | no | no, time limit |
| ceramic jar (unnamed) | no | no, time limit |
| bird figurine (unnamed) | yes, 24.1 m, 5th place | no, time limit |
| stool | no, time limit | yes, 8.0 m |
| chair (unchanged) | yes, 8.0 m | yes, 9.4 m |

- **Two layouts, unnamed targets: 2 of 6 with regions, 1 of 6 without.** Gate 1 asks for 3 of 6 and more than `named`: not met.
- **Regions:** 4, each at an object that moved (5, 5, 28 and 33 cm away): both stools, the jar, the figurine. The basket has none.
- The jar's and the figurine's regions were visited, but looks there did not confirm the target.
- The stool search with regions had found the stool in its first run; that run was lost to the simulator, and the repeats
  ran out of time.

### Pictures of the regions (2026-12-31)

`task_planning/region_pictures.py`: cut the new visit's own pictures around each region (no detector needed), compare them with
the target's name (DFN5B CLIP ViT-H, against the memory's class names; mean of the 3 best of the 10 nearest clear views).

| Layout | jar: its region / best other | figurine: its region / best other |
|---|---|---|
| h3L0 | 0.73 / - | no region / 0.01 |
| h3L1 | no region / **0.56 (vase)** | no region / **0.995 (vase)** |
| h3bL0 | 0.83 / 0.02 | 0.64 / 0.00 |
| h3cL1 | no region / 0.06 | 0.99 / 0.02 |
| h3eL2 | 0.18 / 0.00 | 0.97 / 0.05 |

- **Order:** the target's own region scores highest in all 6 cases that have one (one of them has no rival). The basket never
  scores above 0.02.
- **Confirming:** at 0.15 the pictures are right 6 times and wrong twice (the vase in h3L1). So they only order the regions, and name
  a "best guess" once every region was searched without a find. Best guesses are marked in the results: report them apart.
- The limit of 0.15 was chosen on these layouts. Layouts 3 and 4 are run with the code frozen at this commit.

### Change detection under pose error (E-pose, 2026-12-31)

Slowly drifting pose error added to the new visit (`drift_poses.py`), 7 episodes, 16 unnamed changes, 16 in memory.
"Corrected" = `joint_poses.py` before the update; "fitted floor" = `hyp_floor_fit=true`.

| Median error added | Rules | Unnamed | In memory | False |
|---|---|---|---|---|
| 0 | old / new | 10 / 9-10 of 16 | 11 / 11 | 8 / 3 |
| 1.5 cm | new | 8 | 11 | 4 |
| 2.5 cm | old / new / new, corrected | 9 / **4** / 8 | 11 / 11 / 11 | **82** / 7 / 5 |
| 5 cm | old / new / new, corrected | 8 / **1** / 8 | 12 / 9 / 11 | **200** / 20 / 4 |
| 10 cm | old / new / new, corrected | 6 / **0** / 8 | 4 / 2 / 11 | **176** / 22 / 7 |

- **Without correcting the poses neither rule set works:** the old one floods, the new one misses. Correction is part of the method.
- 0 cm, new rules: 10 with the visit's own detections, 9 when they are rebuilt as in the other rows.
- **Visible changes** (`visible_changes.py`): 5 of the 16 had neither the old place in clear view nor the object at its new place in
  4 or more frames (all four of house_s7003, one in ep000; the house's jar shows in 2 frames). Of the 11 visible ones **8 are found**.
  This split was made after seeing the results: always report 8 of 16 next to 8 of 11.
- Visible and missed: decoration 42 (ep002, ep003), decoration 44 (ep003; only its new place is seen).

**Two faults found on the way**
- **Wrong matches.** house_s7003: 77 of 240 feature pairs join places that only look alike (up to 5 m), and the solver followed them.
  Leaving out pairs far from the robot's poses fixed that but broke explore_7, where tracking really jumped by about 2.9 m over the
  last nine frames. Now: solve from all pairs and from the believable ones, keep the solution most pairs agree with, and every
  jump of more than 0.5 m has to win 5 pairs. Margin on explore_7 is thin (cost 378 against 395), and both numbers were chosen on
  these visits. At 10 cm of drift a few house frames stay up to 84 cm off.
- **Floor.** Cells under z = 0.04 m counted as floor, but the robot's maps have it at 9 cm (explore_7) and 5 cm (explore_9), so it was
  never removed and things on it were cut up differently with each small pose change. `hyp_floor_fit` fits it (default off).

**Real visits with both fixes** (labels by Claude from the pictures; a person has to check them)

| Visit | Held-out pose error | Regions | Really changed | False or unclear |
|---|---|---|---|---|
| explore_7 | 3.0 cm | 4 | 1 (laptop) | 3 |
| explore_9 | 2.7 cm | 5 | 3 (blue mattress) | 2 |

At the limit of 3 false per visit for explore_7 (1 in the earlier best run). Both visits were used for tuning: new recordings decide.

### Search with region pictures, layouts 2 and 3 (2026-12-31)

- **Layout 2 again (not counted, used to build it):** jar found as a best guess (23.9 m, 4 places); basket not found.
- **Layout 3, unfinished:** figurine found by both (14.7 m with regions, 13.8 m without); stool by both (9.7 / 11.2 m); basket and jar not
  found without regions. Basket and jar with regions were lost to the simulator three times each and are to be repeated, as are
  both chair searches: the NVIDIA driver was updated under the running server at 07:00 UTC and the simulator needs a reboot.

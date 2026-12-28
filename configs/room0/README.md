# Room 0 experiments

The dated scripts and original YAML files are snapshots from the server's
`explore_tests` directory. The scripts use absolute server paths and fixed
result directories. Running them unchanged may overwrite old logs. The
original `both` map was assembled with `make_both_scene_20261224.py` from
the RA3D scene. These snapshots do not include maps, checkpoints or frames.

For the history experiment on the existing `explore_room_0_v2_both` memory,
set `SEARCH_CONFIG=configs/room0/explore_room_0_v2_both_history.yaml` for
dynamic search and restart the change detection server with that config.
Use a new output directory and the same starting memory and cached names for
each comparison. Identity matching remains disabled.

Each node's chronological `scene_graph.place_history[id]` in the pickle
records previous context, source and old/new xyz in metres for detected moves
and verified placements at least 10 cm apart. This cutoff filters small
centroid refinements. Inferred child shifts are excluded. Only the latest
previous context enters the relation-aware planner input as `previous_place`.
Existing memories start collecting history on their first configured update.
The final verifier removes obsolete side edges. It does not run RA3D again.

Run a controlled chain from the repository root in the simulator environment
with a fresh output path. Repeat with the original `explore_room_0_v2_both.yaml`
and a separate output path for the control.

```sh
python scripts/sim_search_batch.py configs/room0/room_0_search_matrix_both.yaml \
  /path/to/new-results --config configs/room0/explore_room_0_v2_both_history.yaml \
  --only C1_vase C2_pot C3_vase
```

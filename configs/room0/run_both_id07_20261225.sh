#!/bin/bash
# 2026-12-25 feat/both-plus step 3: the 15-run room_0 matrix on explore_room_0_v2_both_id07 (both + tracker identity
# at min_cosine 0.7, other_names answers stored). Waits for the basket runs. Compare with rt_matrix_both_20261224
# (basket runs: rt_baskets_both_cache_20261225_a/b).
T=/mnt/ravindu/rvk_HDD/Ravindu/explore_tests; W=/mnt/ravindu/rvk_HDD/Ravindu/worktrees/bothplus; M=$T/rt_matrix_both_id07_20261225
while [ ! -e $T/rt_baskets_both_cache_20261225_b/DONE ]; do sleep 60; done
cd $W; source ~/miniconda3/etc/profile.d/conda.sh; conda activate scene_graph
mkdir -p $M; git rev-parse HEAD > $M/commit.txt
SIM_BATCH_MIN_ROOT_GB=5 SEARCH_EMBED_GPU=1 python -u scripts/sim_search_batch.py $T/room_0_search_matrix_both_id07.yaml $M > $M/batch.log 2>&1
touch $M/DONE

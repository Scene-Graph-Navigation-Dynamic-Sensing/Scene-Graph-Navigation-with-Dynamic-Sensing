#!/bin/bash
# 2026-12-24 feat/relations3d, mode both: the 15-run room_0 matrix on explore_room_0_v2_both (the ra3d map with
# geometric + RelateAnything3D side relations, made by make_both_scene_20261224.py). Compare with
# rt_matrix_ra3d_20261222, rt_matrix_t3d_noid_20261221 and rt_matrix_20261220.
T=/mnt/ravindu/rvk_HDD/Ravindu/explore_tests; W=/mnt/ravindu/rvk_HDD/Ravindu/worktrees/relations3d; M=$T/rt_matrix_both_20261224
cd $W; source ~/miniconda3/etc/profile.d/conda.sh; conda activate scene_graph
mkdir -p $M; git rev-parse HEAD > $M/commit.txt
SIM_BATCH_MIN_ROOT_GB=5 SEARCH_EMBED_GPU=1 python -u scripts/sim_search_batch.py $T/room_0_search_matrix_both.yaml $M > $M/batch.log 2>&1
touch $M/DONE

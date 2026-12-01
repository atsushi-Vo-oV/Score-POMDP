#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# goal-arrival benchmark / mirror2goal / light TF-SVGD v2 (SVGD unchanged, score_output_init_scale=0.05, stored replay) / seed 13 (experiment 62).
# 200 PPO updates (64 environments x 128 rollout steps = 1,638,400 steps).
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/trysvgdlight2_mirror2goal_tf-svgd.json"
export SB_POMDP_SHARD_INDEX=4
export SB_POMDP_CAMPAIGN_ID="trysvgdlight2-mirror2goal-tf-svgd-v1"
export SB_POMDP_SEGMENT_UPDATES=200
exec bash jobs/genkai_production.sh

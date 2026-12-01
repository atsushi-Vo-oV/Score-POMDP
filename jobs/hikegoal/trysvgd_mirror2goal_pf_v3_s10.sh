#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# goal-arrival benchmark / mirror2goal / PF v3 (frozen rxn, sigma_min=0.2, symlog) / seed 10 (experiment 62).
# 200 PPO updates (64 environments x 128 rollout steps = 1,638,400 steps).
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/trysvgd_mirror2goal_pf_v3.json"
export SB_POMDP_SHARD_INDEX=1
export SB_POMDP_CAMPAIGN_ID="trysvgd-mirror2goal-pf-v3-v1"
export SB_POMDP_SEGMENT_UPDATES=200
exec bash jobs/genkai_production.sh

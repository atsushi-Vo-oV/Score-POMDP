#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# later-observation prediction follow-up / tps / particle filter v3, later observations, the previous reward as an input, the actor reads the observation, 64 environments, 300 PPO updates / seed 11 (experiment 37).
# Experiment 36's settings (Gaussian policy with a learned state-independent width, bootstrap at the time limit,
# learning rate 1e-3, belief rate 2.5e-4, KAN heads and trunks with grid 16) plus the arm's change.
# 300 PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/trysvgd_tps_pf_v3-hkfprobs64u3.json"
export SB_POMDP_SHARD_INDEX=2
export SB_POMDP_CAMPAIGN_ID="trysvgd-tps-pf-v3-hkfprobs64u3-v1"
export SB_POMDP_SEGMENT_UPDATES=300
exec bash jobs/genkai_production.sh

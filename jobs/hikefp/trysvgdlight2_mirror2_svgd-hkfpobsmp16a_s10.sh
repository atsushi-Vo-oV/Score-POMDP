#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# later-observation prediction follow-up / mirror2 / light TF-SVGD v2, persistence 16, observation scale 0.1, latent 2, later observations by squared error, observation to the actor / seed 10 (experiment 37).
# Experiment 36's settings (Gaussian policy with a learned state-independent width, bootstrap at the time limit,
# learning rate 1e-3, belief rate 2.5e-4, KAN heads and trunks with grid 16) plus the arm's change.
# 200 PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/trysvgdlight2_mirror2_tf-svgd-hkfpobsmp16a.json"
export SB_POMDP_SHARD_INDEX=1
export SB_POMDP_CAMPAIGN_ID="trysvgdlight2-mirror2-tf-svgd-hkfpobsmp16a-v1"
export SB_POMDP_SEGMENT_UPDATES=200
exec bash jobs/genkai_production.sh

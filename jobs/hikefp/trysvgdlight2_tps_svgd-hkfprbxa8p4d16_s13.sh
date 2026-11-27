#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# later-observation prediction follow-up / tps / light TF-SVGD v2, belief only (PPO rate 1e-8), prediction rate 1e-3, fixed step size 0.8, persistence 4.0, observation scale 0.1, latent 16, score width 32 / seed 13 (experiment 37).
# Experiment 36's settings (Gaussian policy with a learned state-independent width, bootstrap at the time limit,
# learning rate 1e-3, belief rate 2.5e-4, KAN heads and trunks with grid 16) plus the arm's change.
# 100 PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/trysvgdlight2_tps_tf-svgd-hkfprbxa8p4d16.json"
export SB_POMDP_SHARD_INDEX=4
export SB_POMDP_CAMPAIGN_ID="trysvgdlight2-tps-tf-svgd-hkfprbxa8p4d16-v1"
export SB_POMDP_SEGMENT_UPDATES=100
exec bash jobs/genkai_production.sh

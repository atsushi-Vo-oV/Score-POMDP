#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# Fourier features of the inputs (k = 1, 2, 4) + PPO fixes / mirror-world Hike (w=4, outside -5) / light TF-SVGD, v2 default / seed 13 (experiment 35).
# Experiment 34's PPO fixes (Gaussian policy with a learned state-independent width, bootstrap at the time limit,
# learning rate 1e-3) plus Fourier features of the inputs (k = 1, 2, 4); everything else as the usual arm.
# 200 PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/trysvgdlight2_mirror2_tf-svgd-hikeff.json"
export SB_POMDP_SHARD_INDEX=4
export SB_POMDP_CAMPAIGN_ID="trysvgdlight2-mirror2-tf-svgd-hikeff-v1"
export SB_POMDP_SEGMENT_UPDATES=200
exec bash jobs/genkai_production.sh

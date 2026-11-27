#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# light belief: later-observation prediction as the belief's only loss, eight-dimensional particles / mirror-world Hike (w=4, outside -5) / light TF-SVGD, v2 default / seed 11 (experiment 36).
# Experiment 35's settings (Gaussian policy with a learned state-independent width, bootstrap at the time limit,
# learning rate 1e-3, KAN heads and trunks with grid 16), the belief at learning rate 2.5e-4, plus the variant.
# 200 PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/trysvgdlight2_mirror2_tf-svgd-hkfpd8.json"
export SB_POMDP_SHARD_INDEX=2
export SB_POMDP_CAMPAIGN_ID="trysvgdlight2-mirror2-tf-svgd-hkfpd8-v1"
export SB_POMDP_SEGMENT_UPDATES=200
exec bash jobs/genkai_production.sh

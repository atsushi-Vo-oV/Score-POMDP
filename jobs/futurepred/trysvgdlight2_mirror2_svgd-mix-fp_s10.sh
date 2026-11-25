#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# later-observation prediction of the belief / mirror-world Hike (w=4, outside -5) / light TF-SVGD, v2 default with the mixture start of the transition network (per particle mixture) / seed 10 (experiment 32).
# No prediction pretraining and no interleaved phases; after every PPO update 96 Adam steps fit the later observations
# (up to 10 steps ahead) and the belief is frozen during PPO.  200 PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/trysvgdlight2_mirror2_tf-svgd-mix-fp.json"
export SB_POMDP_SHARD_INDEX=1
export SB_POMDP_CAMPAIGN_ID="trysvgdlight2-mirror2-tf-svgd-mix-fp-v1"
export SB_POMDP_SEGMENT_UPDATES=200
exec bash jobs/genkai_production.sh

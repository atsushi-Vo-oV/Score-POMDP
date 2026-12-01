"""Generate job scripts for the goal-reaching mirror2 / tps benchmark (experiment 62).

Generates 8 arms x 5 seeds (10..14) = 40 job files under ``jobs/hikegoal/``:
  - mirror2-goal (signpost_width=2.0, goal_radius=1.5, goal_reward=150.0, goal_end=true)
  - tps-goal     (horizon=100, goal_radius=1.5, goal_reward=200.0, goal_end=true)
  x 4 models: light-v2 (SVGD update rule unchanged), GRU, PF v3, observation_mlp.

Run from the repository root:
    python scripts/hikegoal_generate.py
"""
from __future__ import annotations

from pathlib import Path

from sb_pomdp.config import load_config

ROOT = Path(__file__).resolve().parents[1]
LF = "\n"

ARMS = [
    ("mirror2goal", "light2", "trysvgdlight2_mirror2goal_tf-svgd", "trysvgdlight2-mirror2goal-tf-svgd-v1", "trysvgdlight2_mirror2goal_svgd", 200, "light TF-SVGD v2 (SVGD unchanged, score_output_init_scale=0.05, stored replay)"),
    ("mirror2goal", "gru", "trysvgd_mirror2goal_gru", "trysvgd-mirror2goal-gru-v1", "trysvgd_mirror2goal_gru", 200, "GRU (frozen rxn, sigma_min=0.2, symlog)"),
    ("mirror2goal", "pf_v3", "trysvgd_mirror2goal_pf_v3", "trysvgd-mirror2goal-pf-v3-v1", "trysvgd_mirror2goal_pf_v3", 200, "PF v3 (frozen rxn, sigma_min=0.2, symlog)"),
    ("mirror2goal", "mlp", "trysvgd_mirror2goal_mlp", "trysvgd-mirror2goal-mlp-v1", "trysvgd_mirror2goal_mlp", 200, "observation_mlp memoryless baseline"),
    ("tpsgoal", "light2", "trysvgdlight2_tpsgoal_tf-svgd", "trysvgdlight2-tpsgoal-tf-svgd-v1", "trysvgdlight2_tpsgoal_svgd", 200, "light TF-SVGD v2 (SVGD unchanged, score_output_init_scale=0.05, stored replay)"),
    ("tpsgoal", "gru", "trysvgd_tpsgoal_gru", "trysvgd-tpsgoal-gru-v1", "trysvgd_tpsgoal_gru", 200, "GRU (frozen rxn, sigma_min=0.2, symlog)"),
    ("tpsgoal", "pf_v3", "trysvgd_tpsgoal_pf_v3", "trysvgd-tpsgoal-pf-v3-v1", "trysvgd_tpsgoal_pf_v3", 200, "PF v3 (frozen rxn, sigma_min=0.2, symlog)"),
    ("tpsgoal", "mlp", "trysvgd_tpsgoal_mlp", "trysvgd-tpsgoal-mlp-v1", "trysvgd_tpsgoal_mlp", 200, "observation_mlp memoryless baseline"),
]

JOB = """#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# goal-arrival benchmark / {task} / {text} / seed {seed} (experiment 62).
# {updates} PPO updates (64 environments x 128 rollout steps = 1,638,400 steps).
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/{config}.json"
export SB_POMDP_SHARD_INDEX={shard}
export SB_POMDP_CAMPAIGN_ID="{campaign}"
export SB_POMDP_SEGMENT_UPDATES={updates}
exec bash jobs/genkai_production.sh
"""


def main() -> None:
    out_dir = ROOT / "jobs" / "hikegoal"
    out_dir.mkdir(parents=True, exist_ok=True)
    for task, _arm, config_name, campaign, stem, updates, text in ARMS:
        load_config(ROOT / "config" / f"{config_name}.json")
        for seed in range(10, 15):
            (out_dir / f"{stem}_s{seed}.sh").write_text(
                JOB.format(
                    config=config_name,
                    shard=seed - 9,
                    campaign=campaign,
                    updates=updates,
                    seed=seed,
                    task=task,
                    text=text,
                ),
                encoding="utf-8",
                newline=LF,
            )
    print(f"{len(ARMS)} configs validated, {5 * len(ARMS)} jobs written to {out_dir}")


if __name__ == "__main__":
    main()

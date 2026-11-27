"""Generate the light-belief arms for the hike tasks (experiment 36): configs and job files.

Diagnosis (results/reports/pg_2026-11-26/HIKE.md): on mirror2 the trained light belief keeps the body position but not
the mirror frame, although one current observation gives the frame with 98 % accuracy; the actor reads the belief only.
On top of experiment 35's settings (PPO fixes + KAN heads and trunks, grid 16), with the belief and its prediction head
at their own learning rate (ppo.belief_learning_rate = 2.5e-4, the rate of every earlier run; at 1e-3 light v2 seed 11
turned non-finite during the prediction pretraining in experiments 34 and 35):
  blr     nothing else (control for the separate rate)
  obsin   model.policy_observation_input = true   the actor and the critic also read the current observation
  d8      model.belief_latent_dim = 8             eight-dimensional particles instead of the state's two
  fp      model.future_prediction_* (experiment 32)  the belief learns only from predicting the observations up to 10 steps
          ahead (on tps the signs of the position show only in the accumulated effect of the agent's own moves)

Run from the repository root:
    python scripts/hikelight_generate.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LF = chr(10)
TASKS = {
    "mirror2": (200, "mirror-world Hike (w=4, outside -5)"),
    "tps": (100, "Hike |s| observation + teleport 0.03"),
}
BASE_PPO = {"bootstrap_on_truncation": True, "learning_rate": 0.001, "belief_learning_rate": 0.00025}
BASE_MODEL = {"gaussian_std_mode": "parameter", "gaussian_log_std_init": 0.0, "head_network_kind": "kan",
              "trunk_network_kind": "kan", "kan_grid_size": 16}
FP = {"prediction_pretrain_steps": 0, "prediction_interval_updates": 0, "prediction_phase_updates": 0,
            "future_prediction_steps": 96, "future_prediction_max_lead": 10, "future_prediction_learning_rate": 0.0001,
            "future_prediction_hidden": [64, 64], "future_prediction_sigma_min": 0.02, "future_prediction_freeze_belief": True,
            "future_prediction_components": 16, "future_prediction_normalize_observations": True,
            "future_prediction_replay": "stored"}
VARIANTS = {
    "blr": ({}, "separate belief learning rate only"),
    "obsin": ({"policy_observation_input": True}, "actor and critic also read the current observation"),
    "d8": ({"belief_latent_dim": 8}, "eight-dimensional particles"),
    # Experiment 32's later-observation prediction (up to 10 steps ahead) instead of the next-observation prediction:
    # the belief is frozen during PPO and learns from this loss alone (its own rate 1e-4).
    "fp": (FP, "later-observation prediction (10 steps ahead) as the belief's only loss"),
    "fpd8": ({**FP, "belief_latent_dim": 8}, "later-observation prediction as the belief's only loss, eight-dimensional particles"),
}
JOB = """#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# light belief: {variant_text} / {task_text} / {arm_text} / seed {seed} (experiment 36).
# Experiment 35's settings (Gaussian policy with a learned state-independent width, bootstrap at the time limit,
# learning rate 1e-3, KAN heads and trunks with grid 16), the belief at learning rate 2.5e-4, plus the variant.
# {updates} PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/{config}.json"
export SB_POMDP_SHARD_INDEX={shard}
export SB_POMDP_CAMPAIGN_ID="{campaign}"
export SB_POMDP_SEGMENT_UPDATES={updates}
exec bash jobs/genkai_production.sh
"""


def main() -> None:
    (ROOT / "jobs" / "hikelight").mkdir(parents=True, exist_ok=True)
    count = 0
    for variant, (model_keys, variant_text) in VARIANTS.items():
        for task, (updates, task_text) in TASKS.items():
            for prefix, arm_text in (("trysvgdlight2", "light TF-SVGD, v2 default"),):   # v1 dropped (user, 2026-11-27)
                name = f"{prefix}_{task}_tf-svgd-hk{variant}"
                cfg = json.loads((ROOT / "config" / f"{prefix}_{task}_tf-svgd.json").read_text(encoding="utf-8"))
                cfg["experiment"]["label"] = f"{prefix}-{task}-tf-svgd-hk{variant}"
                cfg["comparison"]["continuous_policy_kind"] = "gaussian"
                cfg["ppo"].update(BASE_PPO)
                cfg["model"].update(BASE_MODEL)
                cfg["model"].update(model_keys)
                (ROOT / "config" / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + LF, encoding="utf-8", newline=LF)
                for seed in range(10, 15):
                    text = JOB.format(config=name, shard=seed - 9, campaign=f"{prefix}-{task}-tf-svgd-hk{variant}-v1", updates=updates,
                                      seed=seed, variant_text=variant_text, task_text=task_text, arm_text=arm_text)
                    (ROOT / "jobs" / "hikelight" / f"{prefix}_{task}_svgd-hk{variant}_s{seed}.sh").write_text(text, encoding="utf-8", newline=LF)
                count += 1
    print(f"{count} configs, {5 * count} jobs")


if __name__ == "__main__":
    main()

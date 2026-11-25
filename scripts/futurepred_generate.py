"""Generate the later-observation prediction arms (experiment 32): configs and job files.

Each arm replaces the usual next-observation prediction (pretraining and interleaved phases) by the opt-in
prediction of the later observations of the same episode (``model.future_prediction_*``): after every PPO update the
belief is fitted, for 96 Adam steps, to the observations up to 10 steps ahead, scored per particle (score belief,
particle filter) or as a 16-component mixture (GRU).  During PPO the belief is frozen (only the readout, policy and
critic learn), as in the reveal-walk trials (arm rxn).

  gru / pf_v3            the usual baselines of the task
  svgd                   light TF-SVGD, default v2
  svgd-mix               the same with the mixture start of the transition network (experiment 30)

Run from the repository root:
    python scripts/futurepred_generate.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LF = chr(10)

# task: (PPO updates, source of the GRU config, description of the task for the job header)
TASKS = {
    "mirror2": (200, "mirror-world Hike (w=4, outside -5)"),
    "tps": (100, "Hike |s| observation + teleport 0.03"),
}
FUTURE = {
    "prediction_pretrain_steps": 0,
    "prediction_interval_updates": 0,
    "prediction_phase_updates": 0,
    "future_prediction_steps": 96,
    "future_prediction_max_lead": 10,
    "future_prediction_learning_rate": 0.0001,
    "future_prediction_hidden": [64, 64],
    "future_prediction_sigma_min": 0.02,
    "future_prediction_freeze_belief": True,
    "future_prediction_components": 16,
    "future_prediction_normalize_observations": True,
}
# The same rate for every arm (user, 2026-11-26): the particle filter diverges at 5e-4 and 2e-4 (NaN values in the next
# rollout), so 1e-4 is the largest rate that was stable for all three kinds of model.
MIX = {"transition_persistence_init": 4.0, "transition_persistence_kernel": 4.0}
JOB = """#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# later-observation prediction of the belief / {task_text} / {arm_text} / seed {seed} (experiment 32).
# No prediction pretraining and no interleaved phases; after every PPO update 96 Adam steps fit the later observations
# (up to 10 steps ahead) and the belief is frozen during PPO.  {updates} PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/{config}.json"
export SB_POMDP_SHARD_INDEX={shard}
export SB_POMDP_CAMPAIGN_ID="{campaign}"
export SB_POMDP_SEGMENT_UPDATES={updates}
exec bash jobs/genkai_production.sh
"""


def arms():
    """(config name, source config, label, campaign, job stem, model keys, comparison keys, updates, header fields)."""
    for task, (updates, task_text) in TASKS.items():
        stored = {"future_prediction_replay": "stored"}
        yield (f"trysvgd_{task}_gru-fp", "trysvgd_mirror2_gru" if task == "mirror2" else "trysvgd_tps_base",
               f"trysvgd-{task}-gru-fp", f"trysvgd-{task}-gru-fp-v1", f"trysvgd_{task}_gru-fp",
               {**FUTURE, **stored}, {"methods": ["gru"]}, updates,
               {"task_text": task_text, "arm_text": "GRU (hidden state -> 16-component mixture)"})
        yield (f"trysvgd_{task}_pf_v3-fp", f"trysvgd_{task}_pf_v3", f"trysvgd-{task}-pf-v3-fp",
               f"trysvgd-{task}-pf-v3-fp-v1", f"trysvgd_{task}_pf_v3-fp",
               {**FUTURE, **stored}, {}, updates,
               {"task_text": task_text, "arm_text": "particle filter v3 (per particle, weighted mixture)"})
        for name, extra, text in (
            ("fp", {}, "light TF-SVGD, v2 default (per particle mixture)"),
            ("mix-fp", MIX, "light TF-SVGD, v2 default with the mixture start of the transition network (per particle mixture)"),
        ):
            source = f"trysvgdlight2_{task}_tf-svgd"
            yield (f"trysvgdlight2_{task}_tf-svgd-{name}", source, f"trysvgdlight2-{task}-tf-svgd-{name}",
                   f"trysvgdlight2-{task}-tf-svgd-{name}-v1", f"trysvgdlight2_{task}_svgd-{name}",
                   {**FUTURE, **stored, **extra}, {}, updates,
                   {"task_text": task_text, "arm_text": text})


def main() -> None:
    (ROOT / "jobs" / "futurepred").mkdir(parents=True, exist_ok=True)
    count = 0
    for name, source, label, campaign, stem, keys, comparison, updates, fields in arms():
        cfg = json.loads((ROOT / "config" / f"{source}.json").read_text(encoding="utf-8"))
        cfg["experiment"]["label"] = label
        cfg["model"].update(keys)
        cfg["comparison"].update(comparison)
        (ROOT / "config" / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + LF, encoding="utf-8", newline=LF)
        for seed in range(10, 15):
            text = JOB.format(config=name, shard=seed - 9, campaign=campaign, updates=updates, seed=seed, **fields)
            (ROOT / "jobs" / "futurepred" / f"{stem}_s{seed}.sh").write_text(text, encoding="utf-8", newline=LF)
        count += 1
    print(f"{count} configs, {5 * count} jobs")


if __name__ == "__main__":
    main()

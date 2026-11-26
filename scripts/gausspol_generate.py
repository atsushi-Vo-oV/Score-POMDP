"""Generate the Gaussian-policy arms (experiment 33): configs and job files.

Every arm is the usual config of its model with one change, ``comparison.continuous_policy_kind = "gaussian"``: the
actor is the tanh-Gaussian policy (``TanhGaussianPolicy``) instead of the 5-step diffusion policy that compare.py gives
the score methods, the GRU and the particle filter.  Belief, critic, PPO settings and budgets are unchanged.

  gru / pf_v3            the usual baselines of the task
  svgd (light v2)        light TF-SVGD, default v2
  svgd (light v1)        light TF-SVGD, v1 (anchored first step), shown next to v2 in every new comparison

Run from the repository root:
    python scripts/gausspol_generate.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LF = chr(10)

# task: (PPO updates, description of the task for the job header)
TASKS = {
    "mirror2": (200, "mirror-world Hike (w=4, outside -5)"),
    "tps": (100, "Hike |s| observation + teleport 0.03"),
}
JOB = """#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# Gaussian policy / {task_text} / {arm_text} / seed {seed} (experiment 33).
# The actor is the tanh-Gaussian policy instead of the diffusion policy; everything else as the usual arm.
# {updates} PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/{config}.json"
export SB_POMDP_SHARD_INDEX={shard}
export SB_POMDP_CAMPAIGN_ID="{campaign}"
export SB_POMDP_SEGMENT_UPDATES={updates}
exec bash jobs/genkai_production.sh
"""


def arms():
    """(config name, source config, label, campaign, job stem, comparison keys, updates, header fields)."""
    for task, (updates, task_text) in TASKS.items():
        gaussian = {"continuous_policy_kind": "gaussian"}
        yield (f"trysvgd_{task}_gru-gauss", "trysvgd_mirror2_gru" if task == "mirror2" else "trysvgd_tps_base",
               f"trysvgd-{task}-gru-gauss", f"trysvgd-{task}-gru-gauss-v1", f"trysvgd_{task}_gru-gauss",
               {**gaussian, "methods": ["gru"]}, updates, {"task_text": task_text, "arm_text": "GRU"})
        yield (f"trysvgd_{task}_pf_v3-gauss", f"trysvgd_{task}_pf_v3", f"trysvgd-{task}-pf-v3-gauss",
               f"trysvgd-{task}-pf-v3-gauss-v1", f"trysvgd_{task}_pf_v3-gauss",
               gaussian, updates, {"task_text": task_text, "arm_text": "particle filter v3"})
        for prefix, text in (("trysvgdlight2", "light TF-SVGD, v2 default"), ("trysvgdlight", "light TF-SVGD, v1")):
            yield (f"{prefix}_{task}_tf-svgd-gauss", f"{prefix}_{task}_tf-svgd", f"{prefix}-{task}-tf-svgd-gauss",
                   f"{prefix}-{task}-tf-svgd-gauss-v1", f"{prefix}_{task}_svgd-gauss",
                   gaussian, updates, {"task_text": task_text, "arm_text": text})


def main() -> None:
    (ROOT / "jobs" / "gausspol").mkdir(parents=True, exist_ok=True)
    count = 0
    for name, source, label, campaign, stem, comparison, updates, fields in arms():
        cfg = json.loads((ROOT / "config" / f"{source}.json").read_text(encoding="utf-8"))
        cfg["experiment"]["label"] = label
        cfg["comparison"].update(comparison)
        (ROOT / "config" / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + LF, encoding="utf-8", newline=LF)
        for seed in range(10, 15):
            text = JOB.format(config=name, shard=seed - 9, campaign=campaign, updates=updates, seed=seed, **fields)
            (ROOT / "jobs" / "gausspol" / f"{stem}_s{seed}.sh").write_text(text, encoding="utf-8", newline=LF)
        count += 1
    print(f"{count} configs, {5 * count} jobs")


if __name__ == "__main__":
    main()

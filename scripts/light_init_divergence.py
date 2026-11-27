"""Diagnostic (CPU): largest particle magnitude of an UNTRAINED light model over stochastic episodes.

    python scripts/light_init_divergence.py CONFIG.json [CONFIG.json ...] [--seeds 10,11,12,13,14] [--episodes 16]

The torch seed is the training seed (the trainer seeds before building the model).  2026-11-27 (experiment 41): the
light v2 of mirror2 (hkfpobs) seed 13 reaches 1.1e18 with the usual initialisation and 2.3 with the last layers of the
score networks at 0.01 x; seed 12 stays below 13 either way.  Experiment 50 uses it to check the integrator arms.
"""
import json
import sys

import torch

from sb_pomdp import train as T
from sb_pomdp.envs import make_model_env

args = sys.argv[1:]
seeds = [int(v) for v in args[args.index("--seeds") + 1].split(",")] if "--seeds" in args else [10, 11, 12, 13, 14]
episodes = int(args[args.index("--episodes") + 1]) if "--episodes" in args else 16
configs = [a for a in args if a.endswith(".json")]
task = "mountain_hike"
for path in configs:
    cfg = json.load(open(path, encoding="utf-8"))
    env_cfg = {"name": task, **cfg["environment"]["tasks"][task]}
    for seed in seeds:
        mc = dict(cfg["model"], belief_cuda_graphs=False, belief_compile="off")
        torch.manual_seed(seed)
        probe = make_model_env(task, env_cfg, 0, mc)
        model = T.model_for_environment(probe, mc, torch.device("cpu"))
        peak, spread = [], []
        plain = T._sample_belief

        def sample_belief(m, context, c, **kw):
            p, s = plain(m, context, c, **kw)
            peak.append(float(p.abs().max()))
            spread.append(float(p.std(dim=1).mean()))
            return p, s

        T._sample_belief = sample_belief
        try:
            T.evaluate(model, task=task, environment_config=env_cfg, model_config=mc, episodes=episodes, seed=130000 + seed,
                       device=torch.device("cpu"), deterministic=False)
        finally:
            T._sample_belief = plain
        name = path.replace("\\", "/").split("/")[-1][:-5]
        print(f"{name:48s} seed {seed}: max |particle| {max(peak):.3g}, cloud std first step {spread[0]:.2f}, "
              f"later steps {sum(spread[1:]) / max(1, len(spread) - 1):.2f}", flush=True)

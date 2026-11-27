"""Diagnostic (CPU, experiment 41): largest particle magnitude of the UNTRAINED light v2 (mirror2 hkfpobs config) over
16 stochastic 100-step episodes, with the usual score-network initialisation (scale 1) and the last layers at 0.01 x.
The torch seed is the training seed (the trainer seeds before building the model).  2026-11-27: seed 13 reaches 1.1e18
with scale 1 and 2.3 with 0.01; seed 12 stays below 13 either way.

    python scripts/light_init_divergence.py
"""
import json, sys
import torch
from sb_pomdp import train as T
from sb_pomdp.envs import make_model_env

cfg = json.load(open("config/trysvgdlight2_mirror2_tf-svgd-hkfpobs.json", encoding="utf-8"))
task = "mountain_hike"; env_cfg = {"name": task, **cfg["environment"]["tasks"][task]}
for scale in (1.0, 0.01):
    for seed in (13, 12):
        mc = dict(cfg["model"], belief_cuda_graphs=False, belief_compile="off", score_output_init_scale=scale)
        torch.manual_seed(seed)
        probe = make_model_env(task, env_cfg, 0, mc)
        model = T.model_for_environment(probe, mc, torch.device("cpu"))
        peak = []
        plain = T._sample_belief
        def sb(m, context, c, **kw):
            p, s = plain(m, context, c, **kw)
            peak.append(float(p.abs().max()))
            return p, s
        T._sample_belief = sb
        try:
            T.evaluate(model, task=task, environment_config=env_cfg, model_config=mc, episodes=16, seed=130000 + seed,
                       device=torch.device("cpu"), deterministic=False)
        finally:
            T._sample_belief = plain
        print(f"scale {scale:5.2f} seed {seed}: max |particle| step 1 {peak[0]:.3g}, step 50 {peak[min(49, len(peak)-1)]:.3g}, overall {max(peak):.3g}", flush=True)

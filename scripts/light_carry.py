"""Diagnostic (CPU, experiment 54): how much of the previous cloud's location survives one belief update of the
untrained light v2?

    python scripts/light_carry.py
The previous cloud is N(m, 0.3^2) around a few centres m; the new particles start from the uniform base and are
transported by the model's own update.  carry = slope of (mean of the new cloud) against m."""
import json, sys
import numpy as np, torch
from sb_pomdp import train as T
from sb_pomdp.envs import make_model_env

base = json.load(open("config/trysvgdlight2_tps_tf-svgd-hkfprobsi2.json", encoding="utf-8"))
task = "mountain_hike"; env_cfg = {"name": task, **base["environment"]["tasks"][task]}
def carry(extra, seed=10, batch=256):
    mc = dict(base["model"], belief_cuda_graphs=False, belief_compile="off", **extra)
    torch.manual_seed(seed)
    probe = make_model_env(task, env_cfg, 0, mc)
    model = T.model_for_environment(probe, mc, torch.device("cpu"))
    b = model.belief; K = int(mc["num_particles"]); D = b.state_dim
    g = torch.Generator().manual_seed(0)
    m = torch.empty(batch, 1, D).uniform_(-1.5, 1.5, generator=g)
    prev = m + 0.3 * torch.randn(batch, K, D, generator=g)
    obs = torch.randn(batch, probe.observation_dim, generator=g)
    act = torch.zeros(batch, probe.action_spec.feature_dim)
    init = torch.zeros(batch, dtype=torch.bool)
    n0, n1 = b.draw_particle_noise(obs, num_particles=K, num_steps=int(mc["langevin_steps"]), generator=g)
    with torch.no_grad():
        new, _ = b.particles_from_noise(obs, prev, act, init, initial_noise=n0, langevin_noise=n1,
                                        step_size=float(mc["langevin_step_size"]), track_grad=False, need_scores=False)
    x = m[:, 0].numpy(); y = new.mean(1).numpy()
    slope = float((x * y).sum() / (x * x).sum())
    return slope, float(new.std(1).mean())
for name, extra in (("usual initialisation", {"transition_persistence_init": None, "score_output_init_scale": 1.0}),
                    ("score networks at 0.01 x", {"transition_persistence_init": None, "score_output_init_scale": 0.01}),
                    ("persistence 4", {"transition_persistence_init": 4.0}),
                    ("persistence 32", {"transition_persistence_init": 32.0})):
    rows = [carry(extra, seed=s_) for s_ in (10, 11, 13)]
    print(f"{name:26s} carry per step {np.mean([r[0] for r in rows]):9.3f} (seeds {', '.join(f'{r[0]:.2f}' for r in rows)}), cloud std {np.mean([r[1] for r in rows]):.2f}", flush=True)
for D, hidden in ((None, [8]), (4, [8]), (16, [32])):
    for p_ in (8.0, 12.0, 16.0, 20.0, 24.0):
        extra = {"transition_persistence_init": p_, "belief_latent_dim": D, "energy_hidden": hidden}
        rows = [carry(extra, seed=s_) for s_ in (10, 13)]
        print(f"latent {D or 2:2d} hidden {hidden[0]:2d} p={p_:4.0f}: carry per step {np.mean([r[0] for r in rows]):8.4f}, cloud std {np.mean([r[1] for r in rows]):.3f}", flush=True)

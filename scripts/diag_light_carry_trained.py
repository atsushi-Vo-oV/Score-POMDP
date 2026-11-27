"""How much of the previous cloud survives one belief update in a TRAINED light model?  (CPU, diagnostic)

    python scripts/diag_light_carry_trained.py SEED_DIR [SEED_DIR ...] [--episodes 20]

The tree's own evaluation plays held-out episodes (deterministic policy).  At every non-initial step the belief update
is repeated with the same observation, action and noise but with the previous particles shifted by +-EPS along each
latent axis; C = d(mean of the new cloud) / d(shift) is the carry matrix of that step (identity = nothing is lost,
zero = the new cloud does not depend on where the previous cloud was).  Reported: the mean of the diagonal of C, the
mean largest and smallest singular values, and the product of the mean largest singular value over 10 steps.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from sb_pomdp import train as T
from sb_pomdp.envs import make_env

try:
    from sb_pomdp.envs import make_model_env
except ImportError:
    make_model_env = None
EPS, SEED = 0.05, 2_000_000
args = sys.argv[1:]
EPISODES = int(args[args.index("--episodes") + 1]) if "--episodes" in args else 20
dirs = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--episodes")]

for seed_dir in dirs:
    payload = torch.load(Path(seed_dir) / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    config, task = payload["config"], payload["task"]
    model_config = dict(config["model"], belief_cuda_graphs=False, belief_compile="off")
    env_config = {"name": task, **config["environment"]["tasks"][task]}
    probe = make_model_env(task, env_config, 0, model_config) if make_model_env else make_env(task, env_config, seed=0)
    model = T.model_for_environment(probe, model_config, torch.device("cpu"))
    model.load_state_dict(payload["model"])
    belief = model.belief
    K, L, D = int(model_config["num_particles"]), int(model_config["langevin_steps"]), belief.state_dim
    step = float(model_config["langevin_step_size"])
    carries, spreads = [], []
    plain = T._sample_belief

    def sample_belief(m, context, mc, **kw):
        n0, n1 = belief.draw_particle_noise(context.observation, num_particles=K, num_steps=L, generator=kw.get("generator"))

        def update(previous):
            with torch.no_grad():
                out, scores = belief.particles_from_noise(context.observation, previous, context.previous_action, context.initial,
                                                          initial_noise=n0, langevin_noise=n1, step_size=step, track_grad=False)
            return out, scores

        particles, scores = update(context.previous_particles)
        if not bool(context.initial[0]):
            C = np.zeros((D, D))
            for d in range(D):
                shift = torch.zeros(D); shift[d] = EPS
                up, _ = update(context.previous_particles + shift)
                down, _ = update(context.previous_particles - shift)
                C[:, d] = ((up.mean(1) - down.mean(1))[0] / (2 * EPS)).numpy()
            carries.append(C)
        spreads.append(float(particles.std(1).mean()))
        return particles, scores

    T._sample_belief = sample_belief
    try:
        summary, _ = T.evaluate(model, task=task, environment_config=env_config, model_config=model_config, episodes=EPISODES,
                                seed=SEED, device=torch.device("cpu"), deterministic=True)
    finally:
        T._sample_belief = plain
    C = np.stack(carries)
    sv = np.linalg.svd(C, compute_uv=False)
    label = "/".join(Path(seed_dir).parts[-6:-4] + Path(seed_dir).parts[-1:])
    print(f"{label:70s} return {float(summary['mean_return']):7.1f} | carry: mean diagonal {np.mean(np.diagonal(C, axis1=1, axis2=2)):.3f}, "
          f"largest singular value mean {sv[:, 0].mean():.3f} (median {np.median(sv[:, 0]):.3f}), smallest {sv[:, -1].mean():.3f}; "
          f"cloud std {np.mean(spreads):.2f}", flush=True)

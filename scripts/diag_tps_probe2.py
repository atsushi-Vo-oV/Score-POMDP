"""tps: what does the actor's input know about the position?  GRU / PF / light, evaluation only (CPU), diagnostic.

    python diag_tps_probe2.py SEED_DIR [SEED_DIR ...]

The tree's own evaluation plays 100 held-out episodes (environment seeds 2,000,000 + k, deterministic policy).  At every
step the actor's input is recorded: the condition model.encode(particles, scores) for the light model, the control
features (control_features(hidden features, input)) for GRU / PF.  A ridge linear read-out (fit on 70 episodes, tested
on the other 30) predicts the signs of the true position s and s itself, by the number of steps since the last teleport
(a jump > 1.5 between consecutive states).  The same read-out from the current input alone (observation, and the
previous reward when the run has it) is the memoryless reference.  The true state is used only as the read-out target.
"""
import inspect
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
EPISODES, SEED = 100, 2_000_000


def fit(xtr, ytr, xte):
    a = np.concatenate([xtr, np.ones((len(xtr), 1))], 1)
    w = np.linalg.lstsq(a.T @ a + 1e-3 * np.eye(a.shape[1]) * len(a), a.T @ ytr, rcond=None)[0]
    return np.concatenate([xte, np.ones((len(xte), 1))], 1) @ w


def run(seed_dir):
    payload = torch.load(Path(seed_dir) / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    config, task = payload["config"], payload["task"]
    method = payload.get("method", "score_transformer")
    model_config = dict(config["model"], belief_cuda_graphs=False, belief_compile="off")
    env_config = {"name": task, **config["environment"]["tasks"][task]}
    probe = make_model_env(task, env_config, 0, model_config) if make_model_env else make_env(task, env_config, seed=0)
    device = torch.device("cpu")
    record = []
    if method in ("gru", "rnn", "particle_filter"):
        from sb_pomdp import train_baselines as TB
        model = TB._make_model(probe, method, model_config, config["comparison"], device)
        model.load_state_dict(payload["model"], strict=True)
        plain = model.control_features

        def control_features(features, observation):
            out = plain(features, observation)
            record.append((out[0].detach().numpy().copy(), observation[0, : probe.observation_dim].detach().numpy().copy()))
            return out

        model.control_features = control_features
        fn, kwargs = TB.evaluate_baseline, dict(method=method, task=task, environment_config=env_config, episodes=EPISODES,
                                                 seed=SEED, device=device, deterministic=True, model_config=model_config)
    else:
        model = T.model_for_environment(probe, model_config, device)
        model.load_state_dict(payload["model"])
        plain_sample = T._sample_belief

        def sample_belief(m, context, mc, **kw):
            particles, scores = plain_sample(m, context, mc, **kw)
            with torch.no_grad():
                cond = m.encode(particles, scores)
            record.append((cond[0].numpy().copy(), context.observation[0].numpy().copy()))
            return particles, scores

        T._sample_belief = sample_belief
        fn, kwargs = T.evaluate, dict(task=task, environment_config=env_config, model_config=model_config, episodes=EPISODES,
                                       seed=SEED, device=device, deterministic=True)
    accepted = inspect.signature(fn).parameters
    try:
        summary, detail = fn(model, **{k: v for k, v in kwargs.items() if k in accepted})
    finally:
        if method not in ("gru", "rnn", "particle_filter"):
            T._sample_belief = plain_sample
    cond = np.stack([r[0] for r in record]); obs = np.stack([r[1] for r in record])
    states, ep, since = [], [], []
    for e in range(EPISODES):
        s = np.asarray(detail[f"episode_{e:03d}_states"], dtype=np.float64)
        jump = np.r_[False, np.linalg.norm(np.diff(s, axis=0), axis=1) > 1.5]
        k, last = [], None
        for t in range(len(s)):
            if jump[t]:
                last = t
            k.append(-1 if last is None else t - last)
        states.append(s); ep.append(np.full(len(s), e)); since.append(np.asarray(k))
    states, ep, since = np.concatenate(states), np.concatenate(ep), np.concatenate(since)
    assert len(states) == len(cond), (len(states), len(cond))
    masks = {"no teleport yet": since < 0, "1-5 after": (since >= 0) & (since <= 5), "6-15 after": (since > 5) & (since <= 15),
             ">15 after": since > 15}
    train, test = ep < 70, ep >= 70
    label = "/".join(Path(seed_dir).parts[-6:-4] + Path(seed_dir).parts[-1:])
    ret = float(summary["mean_return"])
    print(f"== {label}  return {ret:.1f}  steps " + " ".join(f"{k}: {int(m.sum())}" for k, m in masks.items()))
    for name, x in (("actor input", cond), ("current input only", obs), ("both", np.concatenate([cond, obs], 1))):
        cells = []
        for mk, mask in masks.items():
            a, b = train & mask, test & mask
            if a.sum() < 50 or b.sum() < 20:
                cells.append(f"{mk}: —")
                continue
            sx = np.mean(np.sign(fit(x[a], np.sign(states[a, 0]), x[b])) == np.sign(states[b, 0]))
            sy = np.mean(np.sign(fit(x[a], np.sign(states[a, 1]), x[b])) == np.sign(states[b, 1]))
            pred = fit(x[a], states[a], x[b])
            r2 = 1 - ((pred - states[b]) ** 2).sum() / ((states[b] - states[b].mean(0)) ** 2).sum()
            cells.append(f"{mk}: sign {0.5 * (sx + sy):.2f} s R2 {r2:.2f}")
        print(f"   {name:18s} " + " | ".join(cells), flush=True)


for d in sys.argv[1:]:
    run(d)

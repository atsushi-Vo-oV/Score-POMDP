"""tps: on the SAME histories a trained agent lived through, what does the exact filter know?  (CPU, diagnostic)

    python scripts/diag_tps_pfsame.py SEED_DIR [SEED_DIR ...] [--stochastic]

--stochastic plays the episodes with the stochastic policy (for runs whose policy is not trained, experiment 53).

The tree's own evaluation plays 100 held-out episodes (environment seeds 2,000,000 + k, deterministic policy) and the
actor's input is recorded at every step (as scripts/diag_tps_probe2.py).  The observations, actions and rewards of
those very episodes are then fed to a particle filter with the TRUE model (4000 particles), once weighting by the
observation only and once also by the received reward (deterministic terrain height, narrow Gaussian of width
SIGMA_R).  Reported on the 30 test episodes, by the number of steps since the last teleport:
  agent      ridge linear read-out of the signs of the position from the actor's input (fit on the other 70 episodes)
  belief     the same read-out from the belief itself: the recurrent features before the actor's projection (GRU / PF),
             or the particles' mean, spread and sorted coordinates (light) - what matters when the actor is untrained
  input      the same read-out from the current input alone
  filter     sign of the posterior mass of the exact filter (no fitting), without and with the reward
and the R2 of the position (read-out / posterior mean).  The true state and the true model are used only here, as
the yardstick; nothing of it enters training.
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

from sb_pomdp import train as T
from sb_pomdp.envs import _fourier_statistics, make_env, mountain_hike_terrain
from sb_pomdp.ppo import control_conditions, encode_conditions

try:
    from sb_pomdp.envs import make_model_env
except ImportError:
    make_model_env = None
EPISODES, SEED, K, SIGMA_R = 100, 2_000_000, 4000, 0.2
DETERMINISTIC = "--stochastic" not in sys.argv


def fit(xtr, ytr, xte):
    a = np.concatenate([xtr, np.ones((len(xtr), 1))], 1)
    w = np.linalg.lstsq(a.T @ a + 1e-3 * np.eye(a.shape[1]) * len(a), a.T @ ytr, rcond=None)[0]
    return np.concatenate([xte, np.ones((len(xte), 1))], 1) @ w


def physical_observations(inputs, task, env_config, model_config):
    """The recorded model inputs with their observation columns in physical units.

    model.input_normalize_observations / model.input_fourier_frequencies feed (o - mean) / std in the first
    observation columns; the exact filter's likelihood needs the raw o, so those columns are mapped back.
    """

    inputs = np.asarray(inputs, dtype=np.float64)
    if not (model_config.get("input_normalize_observations") or model_config.get("input_fourier_frequencies")):
        return inputs
    mean, std = _fourier_statistics(task, env_config)[:2]
    out = inputs.copy()
    out[:, : len(mean)] = out[:, : len(mean)] * std + mean
    return out


def play(seed_dir):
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
        # step() returns the PROJECTED features; the "belief itself" row reads the input of the projection
        projection_inputs = []
        model.condition_projection.register_forward_pre_hook(
            lambda module, args: projection_inputs.append(args[0].detach())
        )

        def control_features(features, observation):
            out = plain(features, observation)
            raw = projection_inputs[-1]
            projection_inputs.clear()
            record.append((out[0].detach().numpy().copy(), observation[0, : probe.observation_dim].detach().numpy().copy(),
                           raw[0].numpy().reshape(-1).copy()))
            return out

        model.control_features = control_features
        fn, kwargs = TB.evaluate_baseline, dict(method=method, task=task, environment_config=env_config, episodes=EPISODES,
                                                 seed=SEED, device=device, deterministic=DETERMINISTIC, model_config=model_config)
        restore = lambda: None
    else:
        model = T.model_for_environment(probe, model_config, device)
        model.load_state_dict(payload["model"])
        plain_sample = T._sample_belief

        def sample_belief(m, context, mc, **kw):
            particles, scores = plain_sample(m, context, mc, **kw)
            with torch.no_grad():
                # the actor's input: the belief condition, with o_t appended under model.policy_observation_input
                cond = control_conditions(m, *encode_conditions(m, particles, scores), context.observation)[0]
            cloud = particles[0]
            raw = torch.cat((cloud.mean(0), cloud.std(0), cloud.sort(0).values.reshape(-1)))
            record.append((cond[0].numpy().copy(), context.observation[0].numpy().copy(), raw.numpy().copy()))
            return particles, scores

        T._sample_belief = sample_belief
        fn, kwargs = T.evaluate, dict(task=task, environment_config=env_config, model_config=model_config, episodes=EPISODES,
                                       seed=SEED, device=device, deterministic=DETERMINISTIC)

        def restore():
            T._sample_belief = plain_sample
    accepted = inspect.signature(fn).parameters
    try:
        summary, detail = fn(model, **{k: v for k, v in kwargs.items() if k in accepted})
    finally:
        restore()
    return summary, detail, record, env_config, model_config


def exact_filter(env_config, obs, actions, rewards, use_reward, rng):
    """Posterior P(x > 0), P(y > 0) and mean of s_t given o_0..o_t, a_0..a_{t-1} (and r_0..r_{t-1}); arrays [T, ...]."""
    e = make_env("mountain_hike", env_config, seed=0)
    box, out_cost = e.box_scale, e.outside_box_cost * e.hill_height

    def terrain(p):
        inside = np.all(np.abs(p) <= box, axis=-1)
        z = mountain_hike_terrain(p[..., 0] / box, p[..., 1] / box, hill_height=e.hill_height, shaping_power=e.shaping_power,
                                  ridges=e.terrain_ridges)
        return np.where(inside, z, out_cost)

    x = rng.normal(e.start_mean, e.start_std, size=(K, 2))
    positive, mean = [], []
    for t in range(len(obs)):
        lw = -0.5 * (((obs[t] - np.abs(x)) / e.observation_noise_std) ** 2).sum(1)
        if use_reward and t > 0:
            lw += -0.5 * ((rewards[t - 1] + e.action_cost * np.linalg.norm(actions[t - 1]) - terrain(x)) / SIGMA_R) ** 2
        w = np.exp(lw - lw.max()); w /= w.sum()
        positive.append((w[:, None] * (x > 0)).sum(0)); mean.append((w[:, None] * x).sum(0))
        x = x[rng.choice(K, K, p=w)]
        if t < len(actions):
            a = np.asarray(actions[t], dtype=np.float64)
            n = np.linalg.norm(a)
            a = a if n <= e.max_action else a / n * e.max_action
            tele = rng.random(K) < e.teleport_probability
            x = np.where(tele[:, None], rng.uniform(-box, box, size=(K, 2)), x + a + rng.normal(0, e.transition_std, size=(K, 2)))
    return np.asarray(positive), np.asarray(mean)


def run(seed_dir):
    summary, detail, record, env_config, model_config = play(seed_dir)
    cond = np.stack([r[0] for r in record]); inp = np.stack([r[1] for r in record])
    physical = physical_observations(inp, env_config["name"], env_config, model_config)
    raw = np.stack([r[2] for r in record])
    raw = (raw - raw.mean(0)) / (raw.std(0) + 1e-6)
    rng = np.random.default_rng(0)
    states, ep, since, post = [], [], [], {False: ([], []), True: ([], [])}
    cursor = 0
    for e in range(EPISODES):
        s = np.asarray(detail[f"episode_{e:03d}_states"], dtype=np.float64)
        acts = np.asarray(detail[f"episode_{e:03d}_actions"], dtype=np.float64)
        rews = np.asarray(detail[f"episode_{e:03d}_rewards"], dtype=np.float64)
        obs = physical[cursor : cursor + len(s), :2]                          # |s| + noise (the first two input entries)
        cursor += len(s)
        jump = np.r_[False, np.linalg.norm(np.diff(s, axis=0), axis=1) > 1.5]
        k, last = [], None
        for t in range(len(s)):
            if jump[t]:
                last = t
            k.append(-1 if last is None else t - last)
        states.append(s); ep.append(np.full(len(s), e)); since.append(np.asarray(k))
        for use_reward in (False, True):
            p, m = exact_filter(env_config, obs, acts, rews, use_reward, rng)
            post[use_reward][0].append(p); post[use_reward][1].append(m)
    states, ep, since = np.concatenate(states), np.concatenate(ep), np.concatenate(since)
    assert len(states) == len(cond) == cursor, (len(states), len(cond), cursor)
    masks = {"no teleport yet": since < 0, "0-5 after": (since >= 0) & (since <= 5), "6-15 after": (since > 5) & (since <= 15),
             ">15 after": since > 15}
    train, test = ep < 70, ep >= 70
    label = "/".join(Path(seed_dir).parts[-6:-4] + Path(seed_dir).parts[-1:])
    print(f"== {label}  return {float(summary['mean_return']):.1f}")
    truth = np.sign(states)

    def r2(pred, mask):
        return 1 - ((pred[mask] - states[mask]) ** 2).sum() / ((states[mask] - states[mask].mean(0)) ** 2).sum()

    rows = {}
    for name, x in (("agent (actor input)", cond), ("belief itself (raw)", raw), ("current input only", inp)):
        cells = []
        for mk, mask in masks.items():
            a, b = train & mask, test & mask
            pred_sign = np.sign(np.stack([fit(x[a], truth[a, d], x[b]) for d in range(2)], 1))
            pred_pos = fit(x[a], states[a], x[b])
            acc = float((pred_sign == truth[b]).mean())
            rr = 1 - ((pred_pos - states[b]) ** 2).sum() / ((states[b] - states[b].mean(0)) ** 2).sum()
            cells.append(f"{mk}: sign {acc:.2f} R2 {rr:.2f}")
        rows[name] = cells
    for use_reward, name in ((False, "exact filter, no reward"), (True, "exact filter, reward")):
        p = np.concatenate(post[use_reward][0]); m = np.concatenate(post[use_reward][1])
        cells = []
        for mk, mask in masks.items():
            b = test & mask
            acc = float((np.sign(p[b] - 0.5) == truth[b]).mean())
            cells.append(f"{mk}: sign {acc:.2f} R2 {r2(m, b):.2f}")
        rows[name] = cells
    for name, cells in rows.items():
        print(f"   {name:24s} " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        run(d)

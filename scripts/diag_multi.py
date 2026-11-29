"""tps / mirror2: is the particle belief two-peaked where the exact posterior is?  (CPU, diagnostic; light v2 and PF v3)

    python diag_multi.py SEED_DIR [SEED_DIR ...] [--stochastic]

The tree's own evaluation plays 100 held-out episodes (environment seeds 2,000,000 + k) and the particle cloud of the
belief is recorded at every step (light: the K transported particles, equal weights; PF: the K particles and their
normalised weights).  The same histories go through the exact filter (true model, 4000 particles, observation and
reward, as diag_tps_pfsame.py), whose posterior is the yardstick.  The true state is used only here, never in training.

Particles live in a learned latent, so each run gets an affine map latent -> position, fitted by least squares from the
cloud MEAN to the true position on the training episodes (0-69) at steps where the exact posterior is sure of both
signs (P(x > 0), P(y > 0) outside [0.05, 0.95]).  Every particle is mapped with it; the statistics below are on the
test episodes (70-99), per axis, and the same statistics are computed for the exact posterior (64 draws).

Steps are binned by the exact posterior's sign balance  bal = min(P(x > 0), P(x < 0))  (0 = sure of the sign,
0.5 = an even split between the mirror positions +|x| and -|x|):
  sure      bal < 0.05          ambiguous   0.2 <= bal <= 0.5
For each bin:
  bal       mean sign balance of the cloud (mapped particles' weighted mass on the minority side)
  split     share of steps whose cloud is split in two: 1-D weighted 2-means on the mapped coordinate, centre distance /
            pooled within-group rms >= 5 (a 1-D uniform sample gives about 3.5, a normal about 2.7), and the lighter group >= 15 % of the mass
  latent    the same split test in the latent itself (2-means on the particles, distance / rms >= 5, both >= 15 %)
  r2        R2 of the cloud mean (mapped) to the true position in that bin
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

from sb_pomdp import train as T
from sb_pomdp.envs import _fourier_statistics, make_env, mountain_hike_terrain

try:
    from sb_pomdp.envs import make_model_env
except ImportError:
    make_model_env = None
EPISODES, SEED, K_EXACT, SIGMA_R, DRAWS = 100, 2_000_000, 4000, 0.2, 64
if "--episodes" in sys.argv:                                   # a quick check only (the split is then 70 % / 30 %)
    EPISODES = int(sys.argv[sys.argv.index("--episodes") + 1]); sys.argv.remove(str(EPISODES))
DETERMINISTIC = "--stochastic" not in sys.argv
DUMP = None                                                    # --dump DIR: per-step arrays for the lag analysis
if "--dump" in sys.argv:
    DUMP = Path(sys.argv[sys.argv.index("--dump") + 1]); sys.argv.remove(str(DUMP)); sys.argv.remove("--dump")


def play(seed_dir):
    payload = torch.load(Path(seed_dir) / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    config, task = payload["config"], payload["task"]
    method = payload.get("method", "score_transformer")
    model_config = dict(config["model"], belief_cuda_graphs=False, belief_compile="off")
    env_config = {"name": task, **config["environment"]["tasks"][task]}
    probe = make_model_env(task, env_config, 0, model_config) if make_model_env else make_env(task, env_config, seed=0)
    device = torch.device("cpu")
    record = []
    if method == "particle_filter":
        from sb_pomdp import train_baselines as TB
        model = TB._make_model(probe, method, model_config, config["comparison"], device)
        model.load_state_dict(payload["model"], strict=True)
        plain_step = model.step

        def step(observation, hidden, episode_start):
            features, next_hidden = plain_step(observation, hidden, episode_start)
            particles, log_weights = model._unpack(next_hidden.detach())      # the filtered cloud after this step
            w = torch.softmax(log_weights[0], 0)
            record.append((particles[0].numpy().copy(), w.numpy().copy(),
                           observation[0, : probe.observation_dim].detach().numpy().copy()))
            return features, next_hidden

        model.step = step
        fn, kwargs = TB.evaluate_baseline, dict(method=method, task=task, environment_config=env_config, episodes=EPISODES,
                                                 seed=SEED, device=device, deterministic=DETERMINISTIC, model_config=model_config)
        restore = lambda: None
    elif method in ("gru", "rnn"):
        # no particle cloud: the recurrent state after each step is recorded as a one-particle "cloud" (for the
        # sign readout of diag_multi_commit.py; the split statistics are then trivially 0)
        from sb_pomdp import train_baselines as TB
        model = TB._make_model(probe, method, model_config, config["comparison"], device)
        model.load_state_dict(payload["model"], strict=True)
        plain_step = model.step

        def step(observation, hidden, episode_start):
            features, next_hidden = plain_step(observation, hidden, episode_start)
            h = next_hidden.detach()[:, 0].reshape(1, -1)
            record.append((h.numpy().copy(), np.ones(1, dtype=np.float32),
                           observation[0, : probe.observation_dim].detach().numpy().copy()))
            return features, next_hidden

        model.step = step
        fn, kwargs = TB.evaluate_baseline, dict(method=method, task=task, environment_config=env_config, episodes=EPISODES,
                                                 seed=SEED, device=device, deterministic=DETERMINISTIC, model_config=model_config)
        restore = lambda: None
    else:
        model = T.model_for_environment(probe, model_config, device)
        model.load_state_dict(payload["model"])
        plain_sample = T._sample_belief

        def sample_belief(m, context, mc, **kw):
            particles, scores = plain_sample(m, context, mc, **kw)
            cloud = particles[0].detach()
            record.append((cloud.numpy().copy(), np.full(len(cloud), 1.0 / len(cloud), dtype=np.float32),
                           context.observation[0].numpy().copy()))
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
    return summary, detail, record, env_config, method, model_config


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


def exact_filter(env_config, obs, actions, rewards, rng):
    """Per step: P(s > 0) per axis [2], posterior mean [2], and DRAWS posterior draws [DRAWS, 2] of the WORLD position
    (observation + reward).  tps: o = |s| + noise.  mirror2: each particle also carries the frame m in {+-1}^2 (uniform at
    the start); o = (m s + noise, m exp(-|s|^2 / 2 w^2) + noise) and the action moves s by m a."""
    e = make_env("mountain_hike", env_config, seed=0)
    box, out_cost = e.box_scale, e.outside_box_cost * e.hill_height
    mirror = bool(getattr(e, "mirror_symmetry", False))

    def reward_of(p):
        inside = np.all(np.abs(p) <= box, axis=-1)
        z = mountain_hike_terrain(p[..., 0] / box, p[..., 1] / box, hill_height=e.hill_height, shaping_power=e.shaping_power,
                                  ridges=e.terrain_ridges)
        z = np.where(inside, z, out_cost)
        if e.goal_reward != 0.0:
            z = np.where(np.linalg.norm(p - e.goal_position, axis=-1) < e.goal_radius, e.goal_reward, z)
        return z

    if e.start_distribution == "uniform":
        x = rng.uniform(-box, box, size=(K_EXACT, 2))
    else:
        centre = np.broadcast_to(e.start_mean, (K_EXACT, 2))
        if e.start_distribution == "mirror_corners":
            centre = centre * rng.choice([-1.0, 1.0], size=(K_EXACT, 2))
        x = rng.normal(centre, e.start_std)
    m = rng.choice([-1.0, 1.0], size=(K_EXACT, 2)) if mirror else np.ones((K_EXACT, 2))
    positive, mean, draws = [], [], []
    for t in range(len(obs)):
        if mirror:
            lw = -0.5 * (((obs[t, :2] - m * x) / e.observation_noise_std) ** 2).sum(1)
            sign = np.exp(-0.5 * (x ** 2).sum(1) / e.signpost_width ** 2)
            lw += -0.5 * (((obs[t, 2:4] - m * sign[:, None]) / max(e.signpost_noise_std, 1e-3)) ** 2).sum(1)
        else:
            lw = -0.5 * (((obs[t, :2] - np.abs(x)) / e.observation_noise_std) ** 2).sum(1)
        if t > 0:
            lw += -0.5 * ((rewards[t - 1] + e.action_cost * np.linalg.norm(actions[t - 1]) - reward_of(x)) / SIGMA_R) ** 2
        w = np.exp(lw - lw.max()); w /= w.sum()
        positive.append((w[:, None] * (x > 0)).sum(0)); mean.append((w[:, None] * x).sum(0))
        draws.append(x[rng.choice(K_EXACT, DRAWS, p=w)])
        keep = rng.choice(K_EXACT, K_EXACT, p=w)
        x, m = x[keep], m[keep]
        if t < len(actions):
            a = np.asarray(actions[t], dtype=np.float64)
            n = np.linalg.norm(a)
            a = a if n <= e.max_action else a / n * e.max_action
            tele = rng.random(K_EXACT) < e.teleport_probability
            x = np.where(tele[:, None], rng.uniform(-box, box, size=(K_EXACT, 2)), x + m * a + rng.normal(0, e.transition_std, size=(K_EXACT, 2)))
    return np.asarray(positive), np.asarray(mean), np.asarray(draws)


def split_1d(v, w):
    """Weighted 2-means on a 1-D sample: (separation ratio, lighter group's mass)."""
    if len(v) < 2:
        return 0.0, 0.0
    order = np.argsort(v); v, w = v[order], w[order]
    best = (np.inf, 0, 0.0)
    cw, cwx, cwx2 = np.cumsum(w), np.cumsum(w * v), np.cumsum(w * v * v)
    tw, twx, twx2 = cw[-1], cwx[-1], cwx2[-1]
    for i in range(len(v) - 1):
        w1, w2 = cw[i], tw - cw[i]
        if w1 <= 0 or w2 <= 0:
            continue
        m1, m2 = cwx[i] / w1, (twx - cwx[i]) / w2
        sse = (cwx2[i] - w1 * m1 * m1) + ((twx2 - cwx2[i]) - w2 * m2 * m2)
        if sse < best[0]:
            best = (sse, i, min(w1, w2) / tw)
    sse, i, light = best
    w1 = cw[i]; m1 = cwx[i] / w1; m2 = (twx - cwx[i]) / (tw - w1)
    rms = np.sqrt(max(sse, 1e-12) / tw)
    return abs(m2 - m1) / rms, light


def split_latent(p, w, iters=20):
    """Weighted 2-means in the latent, started from the two particles farthest apart along the first principal axis."""
    if len(p) < 2:
        return 0.0, 0.0
    c = p - (w[:, None] * p).sum(0)
    axis = np.linalg.svd(c * np.sqrt(w)[:, None], full_matrices=False)[2][0] if p.shape[1] > 1 else np.ones(1)
    proj = c @ axis
    centres = np.stack([p[np.argmin(proj)], p[np.argmax(proj)]])
    for _ in range(iters):
        lab = ((p[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
        for j in range(2):
            if w[lab == j].sum() > 0:
                centres[j] = (w[lab == j, None] * p[lab == j]).sum(0) / w[lab == j].sum()
    lab = ((p[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
    sse = (w * ((p - centres[lab]) ** 2).sum(1)).sum()
    rms = np.sqrt(max(sse, 1e-12) / w.sum())
    mass = np.array([w[lab == 0].sum(), w[lab == 1].sum()]) / w.sum()
    return np.linalg.norm(centres[0] - centres[1]) / rms, mass.min()


def run(seed_dir):
    summary, detail, record, env_config, method, model_config = play(seed_dir)
    clouds = [r[0].astype(np.float64) for r in record]; weights = [r[1].astype(np.float64) for r in record]
    inp = physical_observations(np.stack([r[2] for r in record]), env_config["name"], env_config, model_config)
    rng = np.random.default_rng(0)
    states, ep, pos, emean, edraw = [], [], [], [], []
    cursor = 0
    for e in range(EPISODES):
        s = np.asarray(detail[f"episode_{e:03d}_states"], dtype=np.float64)
        acts = np.asarray(detail[f"episode_{e:03d}_actions"], dtype=np.float64)
        rews = np.asarray(detail[f"episode_{e:03d}_rewards"], dtype=np.float64)
        obs = inp[cursor : cursor + len(s), :4].astype(np.float64)
        cursor += len(s)
        p, m, dr = exact_filter(env_config, obs, acts, rews, rng)
        states.append(s); ep.append(np.full(len(s), e)); pos.append(p); emean.append(m); edraw.append(dr)
    states, ep = np.concatenate(states), np.concatenate(ep)
    pos, emean, edraw = np.concatenate(pos), np.concatenate(emean), np.concatenate(edraw)
    assert len(states) == len(clouds) == cursor, (len(states), len(clouds), cursor)
    cmean = np.stack([(w[:, None] * c).sum(0) for c, w in zip(clouds, weights)])
    sure = np.all(np.minimum(pos, 1 - pos) < 0.05, axis=1)
    train, test = ep < int(0.7 * EPISODES), ep >= int(0.7 * EPISODES)
    a = np.concatenate([cmean, np.ones((len(cmean), 1))], 1)
    fit_rows = train & sure
    W = np.linalg.lstsq(a[fit_rows], states[fit_rows], rcond=None)[0]           # [D + 1, 2]
    mapped = [np.concatenate([c, np.ones((len(c), 1))], 1) @ W for c in clouds]
    label = "/".join(Path(seed_dir).parts[-6:-4] + Path(seed_dir).parts[-1:])
    D = clouds[0].shape[1]
    fit_r2 = 1 - ((a[test & sure] @ W - states[test & sure]) ** 2).sum() / ((states[test & sure] - states[test & sure].mean(0)) ** 2).sum()
    print(f"== {label}  ({method}, K {len(clouds[0])}, latent {D})  return {float(summary['mean_return']):.1f}  "
          f"map R2 on sure test steps {fit_r2:.2f}")
    latent_split = np.array([split_latent(c, w) for c, w in zip(clouds, weights)])
    if DUMP is not None:
        DUMP.mkdir(parents=True, exist_ok=True)
        t_in = np.concatenate([np.arange((ep == e).sum()) for e in range(EPISODES)])
        np.savez(DUMP / (label.replace("/", "_") + ".npz"), ep=ep, t=t_in, pos=pos, latent=latent_split,
                 cloud_pos=np.stack([[(w * (m_[:, d] > 0)).sum() / w.sum() for d in range(2)] for m_, w in zip(mapped, weights)]),
                 ret=float(summary["mean_return"]), states=states, obs=inp.astype(np.float32),
                 clouds=np.stack(clouds).astype(np.float32), weights=np.stack(weights).astype(np.float32))
    rows = {"cloud": [], "exact": []}
    for name, lo, hi in (("sure", 0.0, 0.05), ("ambiguous", 0.2, 0.5)):
        stats = {"cloud": [], "exact": []}
        lat = []
        for i in np.where(test)[0]:
            for d in range(2):
                bal_e = min(pos[i, d], 1 - pos[i, d])
                if not (lo <= bal_e <= hi):
                    continue
                v, w = mapped[i][:, d], weights[i]
                bal_c = min((w * (v > 0)).sum(), (w * (v <= 0)).sum()) / w.sum()
                ratio, light = split_1d(v, w)
                stats["cloud"].append((bal_c, ratio >= 5 and light >= 0.15))
                ev = edraw[i][:, d]; ew = np.full(len(ev), 1.0 / len(ev))
                ratio_e, light_e = split_1d(ev, ew)
                stats["exact"].append((bal_e, ratio_e >= 5 and light_e >= 0.15))
                lat.append(latent_split[i, 0] >= 5 and latent_split[i, 1] >= 0.15)
        n = len(stats["cloud"])
        for who in ("cloud", "exact"):
            arr = np.array(stats[who], dtype=np.float64) if n else np.zeros((0, 2))
            cell = f"{name} (n {n}): bal {arr[:, 0].mean():.2f} split {arr[:, 1].mean():.2f}" if n else f"{name}: none"
            if who == "cloud" and n:
                cell += f" latent {np.mean(lat):.2f}"
            rows[who].append(cell)
    for who, cells in rows.items():
        print(f"   {who:6s} " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        run(d)

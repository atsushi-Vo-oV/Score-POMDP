"""tps / mirror2: does the trained future predictor carry the two mirror hypotheses that the particle cloud does not?  (CPU)

    python scripts/diag_predictor_modes.py SEED_DIR [SEED_DIR ...] [--episodes N] [--leads 1,3,6] [--stochastic]

For runs with model.future_prediction_steps > 0 (light v2 with the auxiliary prediction of later observations).

The tree's own evaluation plays the held-out episodes (environment seeds 2,000,000 + k, deterministic policy unless
--stochastic) and every step's belief particles and previous-action feature are recorded.  The trained predictor (the
checkpoint's "future_prediction") then gives, for step t, lead k and the actions actually taken a_t .. a_{t+k-1}, a
Gaussian mixture over the scaled model input o_{t+k}, exactly as in training:
  set_mixture head:   the cloud is pooled and a network outputs a 16-component mixture;
  per_particle head:  one Gaussian per particle, the mixture over the particles with equal weights.
The yardstick is the exact predictive: the exact filter's posterior at t (4000 particles, the true model, observation and
reward; mirror2 also carries the frame m), DRAWS draws pushed through the true dynamics with the same actions (teleports
included) and observed with the true noise, mapped into the same scaled input space.  Noise-free channels (the previous
reward) are smoothed with the predictor's floor sigma_min, the narrowest width it can output.

Steps are binned by the exact posterior's sign balance at t, bal = min(P(s > 0), P(s < 0)) on the axis of the channel
(the reward channel takes the more ambiguous axis): sure bal < 0.05, ambiguous bal >= 0.2.  Per channel, lead and bin,
on 1-D marginal densities on a grid:
  n            steps
  exact2       share whose exact predictive is two-peaked (two local maxima >= 25 % of the top, the dip between them
               <= 70 % of the lower one)
  pred2|ex2    among those, share whose predictor marginal is two-peaked too
  pred2|ex1    among the exact one-peaked steps, share whose predictor is two-peaked (peaks the exact one does not have)
  H pred       Hellinger distance predictor vs exact (0 = the same density, 1 = disjoint)
  H gauss      the same for the moment-matched single Gaussian (the best a one-peak prediction can do)
  nll          mean -log density of the realised o_{t+k}: predictor / exact / moment-matched Gaussian
  cover        share of the realised values inside the exact predictive's central 95 % (a check of the yardstick)
"""
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

from sb_pomdp import future_prediction as FP
from sb_pomdp import train as T
from sb_pomdp.envs import _fourier_statistics, _reward_statistics, make_env, make_model_env, mountain_hike_terrain

EPISODES, SEED, K_EXACT, SIGMA_R, DRAWS, GRID, SURE_CAP = 100, 2_000_000, 4000, 0.2, 128, 256, 3000
LEADS = (1, 3, 6)
args = sys.argv[1:]
if "--episodes" in args:
    EPISODES = int(args[args.index("--episodes") + 1]); del args[args.index("--episodes") : args.index("--episodes") + 2]
if "--leads" in args:
    LEADS = tuple(int(v) for v in args[args.index("--leads") + 1].split(","))
    del args[args.index("--leads") : args.index("--leads") + 2]
DETERMINISTIC = "--stochastic" not in args
args = [a for a in args if not a.startswith("--")]


def play(seed_dir):
    payload = torch.load(Path(seed_dir) / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    config, task = payload["config"], payload["task"]
    model_config = dict(config["model"], belief_cuda_graphs=False, belief_compile="off")
    env_config = {"name": task, **config["environment"]["tasks"][task]}
    probe = make_model_env(task, env_config, 0, model_config)
    device = torch.device("cpu")
    model = T.model_for_environment(probe, model_config, device)
    model.load_state_dict(payload["model"])
    future = FP.score_future_prediction(model, model_config, action_feature_dim=probe.action_spec.feature_dim,
                                        observation_dim=probe.observation_dim, seed=0, device=device)
    if future is None or "future_prediction" not in payload:
        raise SystemExit(f"{seed_dir}: no future predictor")
    future.load_state_dict(payload["future_prediction"])
    record = []
    plain = T._sample_belief

    def sample_belief(m, context, mc, **kw):
        particles, scores = plain(m, context, mc, **kw)
        record.append((particles[0].detach().numpy().copy(), context.observation[0].detach().numpy().copy(),
                       context.previous_action[0].detach().numpy().copy()))
        return particles, scores

    T._sample_belief = sample_belief
    kwargs = dict(task=task, environment_config=env_config, model_config=model_config, episodes=EPISODES, seed=SEED,
                  device=device, deterministic=DETERMINISTIC)
    try:
        summary, detail = T.evaluate(model, **{k: v for k, v in kwargs.items() if k in inspect.signature(T.evaluate).parameters})
    finally:
        T._sample_belief = plain
    return summary, detail, record, env_config, model_config, future, task


class World:
    """The true model of the hike (as diag_multi.exact_filter)."""

    def __init__(self, env_config):
        e = self.e = make_env("mountain_hike", env_config, seed=0)
        self.box, self.out_cost = e.box_scale, e.outside_box_cost * e.hill_height
        self.mirror = bool(getattr(e, "mirror_symmetry", False))

    def reward_of(self, p):
        e = self.e
        inside = np.all(np.abs(p) <= self.box, axis=-1)
        z = mountain_hike_terrain(p[..., 0] / self.box, p[..., 1] / self.box, hill_height=e.hill_height,
                                  shaping_power=e.shaping_power, ridges=e.terrain_ridges)
        z = np.where(inside, z, self.out_cost)
        if e.goal_reward != 0.0:
            z = np.where(np.linalg.norm(p - e.goal_position, axis=-1) < e.goal_radius, e.goal_reward, z)
        return z

    def start(self, rng, n):
        e = self.e
        if e.start_distribution == "uniform":
            x = rng.uniform(-self.box, self.box, size=(n, 2))
        else:
            centre = np.broadcast_to(e.start_mean, (n, 2))
            if e.start_distribution == "mirror_corners":
                centre = centre * rng.choice([-1.0, 1.0], size=(n, 2))
            x = rng.normal(centre, e.start_std)
        m = rng.choice([-1.0, 1.0], size=(n, 2)) if self.mirror else np.ones((n, 2))
        return x, m

    def move(self, rng, x, m, a):
        e = self.e
        a = np.asarray(a, dtype=np.float64)
        n = np.linalg.norm(a)
        a = a if n <= e.max_action else a / n * e.max_action
        tele = rng.random(len(x)) < e.teleport_probability
        return np.where(tele[:, None], rng.uniform(-self.box, self.box, size=x.shape),
                        x + m * a + rng.normal(0, e.transition_std, size=x.shape))

    def observe_mean(self, x, m):
        """Noise-free observation channels [n, O_base] and their noise widths [O_base]."""
        e = self.e
        if self.mirror:
            sign = np.exp(-0.5 * (x ** 2).sum(1) / e.signpost_width ** 2)
            return (np.concatenate([m * x, m * sign[:, None]], 1),
                    np.array([e.observation_noise_std] * 2 + [max(e.signpost_noise_std, 1e-3)] * 2))
        return np.abs(x), np.array([e.observation_noise_std] * 2)

    def log_likelihood(self, x, m, o):
        mean, sd = self.observe_mean(x, m)
        return -0.5 * (((o[: mean.shape[1]] - mean) / sd) ** 2).sum(1)


def exact_draws(world, obs_raw, actions, rewards, rng):
    """Per step t: P(s > 0) per axis [2] and DRAWS posterior draws (x [DRAWS, 2], m [DRAWS, 2]) given o_0..o_t, r_0..r_{t-1}."""
    e = world.e
    x, m = world.start(rng, K_EXACT)
    positive, draws = [], []
    for t in range(len(obs_raw)):
        lw = world.log_likelihood(x, m, obs_raw[t])
        if t > 0:
            lw += -0.5 * ((rewards[t - 1] + e.action_cost * np.linalg.norm(actions[t - 1]) - world.reward_of(x)) / SIGMA_R) ** 2
        w = np.exp(lw - lw.max()); w /= w.sum()
        positive.append((w[:, None] * (x > 0)).sum(0))
        pick = rng.choice(K_EXACT, DRAWS, p=w)
        draws.append((x[pick].copy(), m[pick].copy()))
        keep = rng.choice(K_EXACT, K_EXACT, p=w)
        x, m = x[keep], m[keep]
        if t < len(actions):
            x = world.move(rng, x, m, actions[t])
    return np.asarray(positive), draws


def two_peaked(p):
    i = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
    i = i[p[i] >= 0.25 * p.max()] if len(i) else i
    if len(i) < 2:
        return False
    a, b = sorted(i[np.argsort(-p[i])[:2]])
    return p[a : b + 1].min() <= 0.7 * min(p[a], p[b])


def mixture_density(y, w, mu, sd):
    """sum_j w_j N(y; mu_j, sd_j^2) for y [G], parameters [J]."""
    z = (y[:, None] - mu[None]) / sd[None]
    return (w[None] * np.exp(-0.5 * z * z) / (np.sqrt(2 * np.pi) * sd[None])).sum(1)


def analyse(seed_dir):
    summary, detail, record, env_config, model_config, future, task = play(seed_dir)
    world = World(env_config)
    predictor, settings = future.predictor, future.settings
    sigma_min = float(settings.sigma_min)
    base_dim = 4 if world.mirror else 2
    norm_obs = bool(model_config.get("input_normalize_observations")) and not model_config.get("input_fourier_frequencies")
    if model_config.get("input_fourier_frequencies"):
        raise SystemExit("Fourier inputs are not supported")
    f_mean, f_std = (_fourier_statistics(task, env_config)[:2] if norm_obs else (np.zeros(base_dim), np.ones(base_dim)))
    f_mean, f_std = np.asarray(f_mean, dtype=np.float64)[:base_dim], np.asarray(f_std, dtype=np.float64)[:base_dim]
    prev_reward = bool(model_config.get("input_previous_reward"))
    r_mean, r_std = _reward_statistics(task, env_config) if prev_reward else (0.0, 1.0)
    if settings.normalize:
        run_std = (future.observation_m2 / max(future.observation_count, 1.0)).sqrt().numpy()
        run_std = np.where(run_std < 1e-6, 1.0, run_std)
        run_mean = future.observation_mean.numpy()
    else:
        run_mean, run_std = np.zeros(len(record[0][1])), np.ones(len(record[0][1]))
    channels = base_dim + (1 if prev_reward else 0)
    names = (["o_x", "o_y", "sign_x", "sign_y"] if world.mirror else ["|x|", "|y|"])[:base_dim] + (["r_prev"] if prev_reward else [])

    rng = np.random.default_rng(0)
    cursor = 0
    rows = []    # (channel, lead, bal, exact2, pred2, H pred, H gauss, nll pred, nll exact, nll gauss, covered)
    for ep in range(EPISODES):
        s = np.asarray(detail[f"episode_{ep:03d}_states"], dtype=np.float64)
        acts = np.asarray(detail[f"episode_{ep:03d}_actions"], dtype=np.float64)
        rews = np.asarray(detail[f"episode_{ep:03d}_rewards"], dtype=np.float64)
        steps = len(s)
        rec = record[cursor : cursor + steps]
        cursor += steps
        model_in = np.stack([r[1] for r in rec]).astype(np.float64)
        obs_raw = model_in[:, :base_dim] * f_std + f_mean
        positive, draws = exact_draws(world, obs_raw, acts, rews, rng)
        bal = np.minimum(positive, 1 - positive)
        particles = torch.as_tensor(np.stack([r[0] for r in rec]))
        prev_act = torch.as_tensor(np.stack([r[2] for r in rec]))
        # predictor mixtures for every (t, k) with t + k inside the episode
        t_idx, leads = [], []
        for k in LEADS:
            for t in range(steps - k):
                t_idx.append(t); leads.append(k)
        if not t_idx:
            continue
        t_idx, leads = torch.as_tensor(t_idx), torch.as_tensor(leads)
        acts_feat = FP.actions_between(prev_act, t_idx, torch.zeros_like(t_idx), leads, settings.max_lead) \
            if prev_act.ndim == 3 else FP.actions_between(prev_act[:, None], t_idx, torch.zeros_like(t_idx), leads, settings.max_lead)
        with torch.no_grad():
            side = predictor._side(acts_feat.to(particles.dtype), leads)
            states = particles[t_idx]
            if predictor.kind == "particles":
                out = predictor.network(torch.cat((states, side[:, None, :].expand(-1, states.shape[1], -1)), dim=-1))
                mean, log_std = out.chunk(2, dim=-1)
                weight = torch.full(mean.shape[:2], 1.0 / mean.shape[1])
            else:
                pooled = predictor._pooled(states, None)
                out = predictor.network(torch.cat((pooled, side), dim=-1)).reshape(len(t_idx), predictor.components, -1)
                weight = torch.softmax(out[..., 0], dim=1)
                mean, log_std = out[..., 1 : 1 + channels], out[..., 1 + channels :]
            sd = log_std.clamp(FP._LOG_STD_MIN, FP._LOG_STD_MAX).exp().clamp_min(sigma_min)
        weight, mean, sd = weight.numpy().astype(np.float64), mean.numpy().astype(np.float64), sd.numpy().astype(np.float64)
        realised = (model_in - run_mean) / run_std
        # exact predictive: push each step's draws forward once and read the requested leads
        exact = {}
        for t in range(steps - min(LEADS)):
            x, m = draws[t]
            x = x.copy()
            for j in range(max(LEADS)):
                if t + j + 1 >= steps:
                    break
                x = world.move(rng, x, m, acts[t + j])
                k = j + 1
                if k in LEADS:
                    mu, noise = world.observe_mean(x, m)
                    mu_in, sd_in = (mu - f_mean) / f_std, np.broadcast_to(noise / f_std, mu.shape)
                    if prev_reward:
                        r = world.reward_of(x) - world.e.action_cost * np.linalg.norm(acts[t + j])
                        mu_in = np.concatenate([mu_in, ((r - r_mean) / r_std)[:, None]], 1)
                        sd_in = np.concatenate([sd_in, np.zeros((len(x), 1))], 1)
                    mu_s = (mu_in - run_mean) / run_std
                    sd_s = np.maximum(sd_in / run_std, sigma_min)
                    exact[(t, k)] = (mu_s, sd_s)
        for i in range(len(t_idx)):
            t, k = int(t_idx[i]), int(leads[i])
            if (t, k) not in exact:
                continue
            mu_s, sd_s = exact[(t, k)]
            for c in range(channels):
                axis = c % 2 if c < base_dim else int(np.argmax(bal[t]))
                b = bal[t, axis]
                if not (b < 0.05 or b >= 0.2):
                    continue
                lo = min((mu_s[:, c] - 4 * sd_s[:, c]).min(), (mean[i, :, c] - 4 * sd[i, :, c]).min())
                hi = max((mu_s[:, c] + 4 * sd_s[:, c]).max(), (mean[i, :, c] + 4 * sd[i, :, c]).max())
                y = np.linspace(lo, hi, GRID); dy = y[1] - y[0]
                w_ex = np.full(len(mu_s), 1.0 / len(mu_s))
                p_ex = mixture_density(y, w_ex, mu_s[:, c], sd_s[:, c])
                p_pr = mixture_density(y, weight[i], mean[i, :, c], sd[i, :, c])
                p_ex /= p_ex.sum() * dy; p_pr /= p_pr.sum() * dy
                g_mu = (p_ex * y).sum() * dy
                g_sd = np.sqrt(max(((y - g_mu) ** 2 * p_ex).sum() * dy, 1e-12))
                p_g = np.exp(-0.5 * ((y - g_mu) / g_sd) ** 2) / (np.sqrt(2 * np.pi) * g_sd)
                hell = lambda q: np.sqrt(max(0.0, 1.0 - np.sqrt(p_ex * q).sum() * dy))
                v = realised[t + k, c]
                d_pr = mixture_density(np.array([v]), weight[i], mean[i, :, c], sd[i, :, c])[0]
                d_ex = mixture_density(np.array([v]), w_ex, mu_s[:, c], sd_s[:, c])[0]
                d_g = np.exp(-0.5 * ((v - g_mu) / g_sd) ** 2) / (np.sqrt(2 * np.pi) * g_sd)
                cdf = np.cumsum(p_ex) * dy
                q = np.interp(v, y, cdf, left=0.0, right=1.0)
                rows.append((c, k, b, two_peaked(p_ex), two_peaked(p_pr), hell(p_pr), hell(p_g),
                             -np.log(max(d_pr, 1e-300)), -np.log(max(d_ex, 1e-300)), -np.log(max(d_g, 1e-300)),
                             0.025 <= q <= 0.975))
    rows = np.array(rows, dtype=np.float64)
    head = predictor.kind if predictor.kind != "set" else "set_mixture"
    print(f"== {Path(seed_dir).parts[-6]}/{Path(seed_dir).name}  ({task}, head {head}, latent {particles.shape[-1]}, "
          f"K {particles.shape[1]})  return {float(summary['mean_return']):.1f}", flush=True)
    print(f"   {'channel':7s} {'lead':>4s} {'bin':9s} {'n':>5s} {'exact2':>6s} {'pred2|ex2':>9s} {'pred2|ex1':>9s} "
          f"{'H pred':>6s} {'H gauss':>7s}  {'nll pred/exact/gauss':>22s} {'cover':>5s}")
    for c in range(channels):
        for k in LEADS:
            for label, sel in (("sure", lambda b: b < 0.05), ("ambiguous", lambda b: b >= 0.2)):
                r = rows[(rows[:, 0] == c) & (rows[:, 1] == k) & sel(rows[:, 2])]
                if label == "sure" and len(r) > SURE_CAP:
                    r = r[np.random.default_rng(1).choice(len(r), SURE_CAP, replace=False)]
                if not len(r):
                    continue
                ex2 = r[:, 3] > 0.5
                p2e2 = f"{r[ex2, 4].mean():.2f}" if ex2.any() else "-"
                p2e1 = f"{r[~ex2, 4].mean():.2f}" if (~ex2).any() else "-"
                print(f"   {names[c]:7s} {k:4d} {label:9s} {len(r):5d} {ex2.mean():6.2f} {p2e2:>9s} {p2e1:>9s} "
                      f"{r[:, 5].mean():6.2f} {r[:, 6].mean():7.2f}  {r[:, 7].mean():6.2f} / {r[:, 8].mean():5.2f} / "
                      f"{r[:, 9].mean():5.2f} {r[:, 10].mean():5.2f}", flush=True)


if __name__ == "__main__":
    for d in args:
        analyse(d)

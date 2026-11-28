"""How long does the learned belief take to become sure of the sign, compared with the exact posterior?  (diagnostic)

    python diag_multi_commit.py DUMP.npz [DUMP.npz ...]        (files written by diag_multi.py --dump)

A logistic readout of the TRUE sign of each position axis (s_d > 0) is fitted on the training episodes (0-69), all steps,
from
  belief   the weighted mean and weighted standard deviation of the cloud in the latent (GRU: the recurrent state)
  obs      the current observation alone (the same vector the model reads; with the previous reward when it has one)
and evaluated on the test episodes (70-99).  The yardstick is the exact posterior P(s_d > 0) (true model, 4000 particles).
Events: the stretches where the exact posterior is ambiguous on axis d (min(P, 1 - P) >= 0.2).  For each event:
  aligned   mean P(true sign) at k steps after the stretch starts (k = -2 .. 15): exact / belief / obs
  resolved  the same, aligned at the step where the exact posterior is sure again (end of the stretch)
  t90       steps from the start of the stretch until P(true sign) >= 0.9 first (median over the events that reach it
            within the episode; the share that reach it)
  delay     belief t90 minus exact t90, per event where both reach it (median, mean, share with delay > 2)
  wrong     share of events in which P(true sign) <= 0.1 at some step before it reaches 0.9 (a confident wrong commit)
"""
import sys

import numpy as np

K_RANGE = range(-2, 16)


def logistic_fit(x, y, lam=1.0, iters=30):
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1.0
    z = np.concatenate([(x - mu) / sd, np.ones((len(x), 1))], 1)
    w = np.zeros(z.shape[1])
    reg = lam * np.eye(z.shape[1]); reg[-1, -1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        g = z.T @ (p - y) + reg @ w
        h = (z * (p * (1 - p))[:, None]).T @ z + reg + 1e-6 * np.eye(len(w))
        w -= np.linalg.solve(h, g)
    return lambda xx: 1 / (1 + np.exp(-np.clip(np.concatenate([(xx - mu) / sd, np.ones((len(xx), 1))], 1) @ w, -30, 30)))


def stretches(flag):
    out, i = [], 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j < len(flag) and flag[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def first(cond):
    idx = np.where(cond)[0]
    return int(idx[0]) if len(idx) else None


def fmt(xs):
    return " ".join("  . " if np.isnan(x) else f"{x:4.2f}" for x in xs)


for path in sys.argv[1:]:
    z = np.load(path)
    ep, pos, states, obs = z["ep"], z["pos"], z["states"], z["obs"].astype(np.float64)
    clouds, weights = z["clouds"].astype(np.float64), z["weights"].astype(np.float64)
    wn = weights / weights.sum(1, keepdims=True)
    mean = (wn[..., None] * clouds).sum(1)
    std = np.sqrt(np.maximum((wn[..., None] * (clouds - mean[:, None]) ** 2).sum(1), 0))
    feats = {"belief": np.concatenate([mean, std], 1), "obs": obs}
    n_ep = int(ep.max()) + 1
    train, test = ep < int(0.7 * n_ep), ep >= int(0.7 * n_ep)
    name = path.replace("\\", "/").split("/")[-1]
    print(f"== {name}  return {float(z['ret']):.1f}  K {clouds.shape[1]}  latent {clouds.shape[2]}  test steps {test.sum()}")
    true_p = {}                                                  # who -> [N, 2]  P(true sign)
    truth = states > 0
    true_p["exact"] = np.where(truth, pos, 1 - pos)
    for who, x in feats.items():
        cols = []
        for d in range(2):
            f = logistic_fit(x[train], truth[train, d].astype(np.float64))
            p = f(x)
            cols.append(np.where(truth[:, d], p, 1 - p))
        true_p[who] = np.stack(cols, 1)
    amb = np.minimum(pos, 1 - pos) >= 0.2
    sure = np.minimum(pos, 1 - pos) < 0.05
    for who in ("belief", "obs"):
        acc_s = np.mean(true_p[who][test][sure[test]] > 0.5); acc_a = np.mean(true_p[who][test][amb[test]] > 0.5)
        print(f"   accuracy of the {who:6s} readout on test steps: sure {acc_s:.2f}  ambiguous {acc_a:.2f}")
    aligned = {w: {k: [] for k in K_RANGE} for w in true_p}
    resolved = {w: {k: [] for k in K_RANGE} for w in true_p}
    t90 = {w: [] for w in true_p}
    wrong = {w: [] for w in true_p}
    delays = []
    n_events = 0
    for e in range(int(0.7 * n_ep), n_ep):
        idx = np.where(ep == e)[0]
        for d in range(2):
            for i, j in stretches(amb[idx, d]):
                n_events += 1
                tt = {}
                for w in true_p:
                    p = true_p[w][idx, d]
                    for k in K_RANGE:
                        if 0 <= i + k < len(idx):
                            aligned[w][k].append(p[i + k])
                        if 0 <= j + k < len(idx):
                            resolved[w][k].append(p[j + k])
                    hit = first(p[i:] >= 0.9)
                    tt[w] = hit
                    t90[w].append(hit)
                    stop = len(p) - i if hit is None else hit
                    wrong[w].append(bool(np.any(p[i : i + stop] <= 0.1)))
                if tt["exact"] is not None and tt["belief"] is not None:
                    delays.append(tt["belief"] - tt["exact"])
    print(f"   events (ambiguous stretches, both axes, test episodes): {n_events}")
    print(f"   aligned at the start, k = -2..15   P(true sign)")
    for w in true_p:
        print(f"     {w:6s} {fmt([np.mean(aligned[w][k]) if aligned[w][k] else np.nan for k in K_RANGE])}")
    print(f"   aligned at the exact posterior's resolution, k = -2..15")
    for w in true_p:
        print(f"     {w:6s} {fmt([np.mean(resolved[w][k]) if resolved[w][k] else np.nan for k in K_RANGE])}")
    for w in true_p:
        reached = [t for t in t90[w] if t is not None]
        med = np.median(reached) if reached else np.nan
        print(f"   t90 {w:6s}: median {med:.0f}  mean {np.mean(reached) if reached else np.nan:.1f}  reached {len(reached) / max(len(t90[w]), 1):.2f}"
              f"  confident-wrong before {np.mean(wrong[w]):.2f}")
    if delays:
        dl = np.array(delays)
        print(f"   delay belief - exact: median {np.median(dl):.0f}  mean {dl.mean():.1f}  share > 2 steps {np.mean(dl > 2):.2f}  n {len(dl)}")

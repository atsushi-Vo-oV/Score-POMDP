"""Lag analysis of the multimodality probe: does the cloud split LATER than the exact posterior does?  (diagnostic)

    python diag_multi_lag.py DUMP.npz [DUMP.npz ...]        (the files written by diag_multi.py --dump)

Per step: the exact posterior is "ambiguous" when either axis has  min(P(s > 0), P(s < 0)) >= 0.2 ; the cloud is "split"
when the latent 2-means test passes (distance / rms >= 5, lighter group >= 15 %), as in diag_multi.py.  All 100 episodes
are used (no map is needed).  Printed:
  runs      length of the ambiguous stretches of the exact posterior (median, mean, share of length 1-2)
  onset     split rate k steps after an ambiguous stretch starts (k = -3 .. 15), and the same for its end
  far       split rate on sure steps at least 10 steps away from any ambiguous step (a lag cannot explain splits there)
  lag       split rate at t + k given ambiguous / given sure at t (k = 0 .. 10); a lagged belief peaks at k > 0
"""
import sys

import numpy as np


def stretches(flag):
    """(start, end) of the runs of True, end exclusive."""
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


def fmt(xs):
    return " ".join("  . " if np.isnan(x) else f"{x:4.2f}" for x in xs)


for path in sys.argv[1:]:
    z = np.load(path)
    ep, pos, lat = z["ep"], z["pos"], z["latent"]
    amb = np.minimum(pos, 1 - pos).max(1) >= 0.2
    split = (lat[:, 0] >= 5) & (lat[:, 1] >= 0.15)
    lengths, on, off, lag_a, lag_s, far = [], {k: [] for k in range(-3, 16)}, {k: [] for k in range(-3, 16)}, \
        {k: [] for k in range(11)}, {k: [] for k in range(11)}, []
    starts = []
    for e in np.unique(ep):
        idx = np.where(ep == e)[0]
        a, s = amb[idx], split[idx]
        n = len(idx)
        runs = stretches(a)
        lengths += [j - i for i, j in runs]
        starts += [i for i, _ in runs]
        for i, j in runs:
            for k in on:
                if 0 <= i + k < n:
                    on[k].append(s[i + k])
                if 0 <= j - 1 + k < n:
                    off[k].append(s[j - 1 + k])
        dist = np.full(n, np.inf)
        for t in np.where(a)[0]:
            dist = np.minimum(dist, np.abs(np.arange(n) - t))
        far += list(s[(~a) & (dist >= 10)])
        for k in lag_a:
            if k < n:
                lag_a[k] += list(s[k:][a[: n - k]]); lag_s[k] += list(s[k:][~a[: n - k]])
    lengths = np.array(lengths)
    m = lambda v: float(np.mean(v)) if len(v) else np.nan
    print(f"== {path.split('/')[-1].split(chr(92))[-1]}  return {float(z['ret']):.1f}  steps {len(ep)}  ambiguous {amb.mean():.2f}  "
          f"split {split.mean():.2f}")
    print(f"   runs    n {len(lengths)}  median {np.median(lengths):.0f}  mean {lengths.mean():.1f}  "
          f"length 1-2 {np.mean(lengths <= 2):.2f}  starting at t = 0 {np.mean(np.array(starts) == 0):.2f}")
    print(f"   onset   k=-3..15: {fmt([m(on[k]) for k in on])}")
    print(f"   end     k=-3..15: {fmt([m(off[k]) for k in off])}")
    print(f"   far sure steps (>= 10 from ambiguity): n {len(far)}  split {m(far):.2f}")
    print(f"   lag     k=0..10  | ambiguous at t: {fmt([m(lag_a[k]) for k in lag_a])}")
    print(f"                    | sure at t:      {fmt([m(lag_s[k]) for k in lag_s])}")

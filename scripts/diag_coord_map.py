"""Fit the coordinate map between the true position and a light belief's learned latent.

Reads the per-step npz files written by scripts/diag_multi.py --dump (true position `states`,
exact posterior sign probabilities `pos`, particle clouds `clouds` with `weights`).

Only steps where the exact posterior is sure of both signs are used (min(P, 1 - P) < 0.05 on
both axes), so the true position is effectively known and the cloud mean should be a point
estimate of it.  Episodes are split 70 / 30 into fit / test.

Maps (k-nearest-neighbour regression, k = --k, inputs scaled by median / IQR; R2 on the test
steps, computed on latent inliers within 6 IQR of the median because the v2 latent is unbounded):
  true -> latent   g(s)    and   g(|s|)   (folded input)
  latent -> true   h(z)->s and   h(z)->|s|
Reading: a latent that is a signed coordinate gives R2(s -> z) > R2(|s| -> z) and
R2(z -> s) close to R2(z -> |s|).  A folded latent (keeps |x| but not the sign) gives
R2(|s| -> z) ~ R2(s -> z) and R2(z -> s) << R2(z -> |s|).
`mirror gap`: |g(s) - g(mirror(s))| / latent spread, per axis (kNN noise alone makes it > 0,
so compare across runs rather than with 0).
mirror2 only: the observation is m * x with a per-episode mirror m in {-1, 1}^2.  m is recovered
per episode and axis as sign(sum_t obs_t * x_t), and the maps are also fitted for the observed
("body") frame m * x.

--grid OUT.npz additionally saves the fitted g evaluated on a grid of true positions
(for drawing the deformed grid) and the test pairs.

Usage: python scripts/diag_coord_map.py DUMP.npz [DUMP2.npz ...] [--k 25] [--grid OUT_DIR]
"""

from __future__ import annotations

import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

K = 25
GRID = None
if "--k" in sys.argv:
    K = int(sys.argv[sys.argv.index("--k") + 1])
    del sys.argv[sys.argv.index("--k") : sys.argv.index("--k") + 2]
if "--grid" in sys.argv:
    GRID = Path(sys.argv[sys.argv.index("--grid") + 1])
    del sys.argv[sys.argv.index("--grid") : sys.argv.index("--grid") + 2]


class Knn:
    """k-nearest-neighbour regression with median / IQR input scaling (no extrapolation blow-up)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, k: int = K):
        self.med = np.median(x, 0)
        self.iqr = np.subtract(*np.percentile(x, [75, 25], 0)) + 1e-9
        self.x, self.y, self.k = (x - self.med) / self.iqr, y, k

    def __call__(self, q: np.ndarray, chunk: int = 2048) -> np.ndarray:
        q = (q - self.med) / self.iqr
        out = []
        for i in range(0, len(q), chunk):
            d = ((q[i : i + chunk, None, :] - self.x[None]) ** 2).sum(-1)
            idx = np.argpartition(d, self.k, axis=1)[:, : self.k]
            out.append(self.y[idx].mean(1))
        return np.concatenate(out)


def r2(pred: np.ndarray, y: np.ndarray) -> float:
    return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def run(path: Path) -> None:
    d = np.load(path)
    s, sign_p, ep = d["states"], d["pos"], d["ep"]
    clouds, w = d["clouds"].astype(np.float64), d["weights"].astype(np.float64)
    z = (w[..., None] * clouds).sum(1) / w.sum(1, keepdims=True)
    sure = np.all(np.minimum(sign_p, 1 - sign_p) < 0.05, axis=1)
    fit = sure & (ep < int(0.7 * (ep.max() + 1)))
    test = sure & ~fit
    a = np.abs(s)
    med = np.median(z[sure], 0)
    iqr = np.subtract(*np.percentile(z[sure], [75, 25], 0)) + 1e-9
    inl = np.all(np.abs(z - med) < 6 * iqr, axis=1)
    fit, test = fit & inl, test & inl
    g, g_abs = Knn(s[fit], z[fit]), Knn(a[fit], z[fit])
    h, h_abs = Knn(z[fit], s[fit]), Knn(z[fit], a[fit])
    spread = z[test].std(0).mean()
    gaps = []
    for axis in range(s.shape[1]):
        m = s[test].copy()
        m[:, axis] *= -1
        gaps.append(np.linalg.norm(g(s[test]) - g(m), axis=1).mean() / spread)
    # per-axis sign readout from the latent through h (the sign of the decoded coordinate)
    sign_acc = (np.sign(h(z[test])) == np.sign(s[test])).mean(0)
    outl = 1 - inl[sure].mean()
    frame = ""
    if "mirror2" in path.name:
        obs = d["obs"][:, :2].astype(np.float64)
        m = np.ones_like(s)
        for e in np.unique(ep):
            rows = ep == e
            m[rows] = np.where((obs[rows] * s[rows]).sum(0) >= 0, 1.0, -1.0)
        b = m * s
        gb, hb = Knn(b[fit], z[fit]), Knn(z[fit], b[fit])
        frame = (f" | body frame m*x: true->latent R2 {r2(gb(b[test]), z[test]):5.2f}  latent->true R2 "
                 f"{r2(hb(z[test]), b[test]):5.2f}  sign via h {(np.sign(hb(z[test])) == np.sign(b[test])).mean():.2f}")
    name = path.stem.replace("-v1_shard00", " s").replace("_seed_0", "/")
    print(f"{name:58s} D={z.shape[1]} sure {sure.mean():.2f} out {outl:.3f} | true->latent R2  s {r2(g(s[test]), z[test]):5.2f}  |s| "
          f"{r2(g_abs(a[test]), z[test]):5.2f} | latent->true R2  s {r2(h(z[test]), s[test]):5.2f}  |s| "
          f"{r2(h_abs(z[test]), a[test]):5.2f} | mirror gap x {gaps[0]:.2f} y {gaps[1]:.2f} | sign via h "
          f"x {sign_acc[0]:.2f} y {sign_acc[1]:.2f}  ret {float(d['ret']):.1f}{frame}")
    if GRID is not None:
        GRID.mkdir(parents=True, exist_ok=True)
        lim = np.abs(s[sure]).max()
        u = np.linspace(-lim, lim, 41)
        gx, gy = np.meshgrid(u, u)
        pts = np.stack([gx.ravel(), gy.ravel()], 1)
        np.savez(GRID / (path.stem + "_coordmap.npz"), grid_true=pts, grid_latent=g(pts), test_true=s[test],
                 test_latent=z[test], k=K)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(Path(arg))

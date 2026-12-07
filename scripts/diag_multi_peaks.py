"""tps / mirror2: when the particle cloud splits in two, is each group one mirror hypothesis, with the exact mass?  (CPU)

    python scripts/diag_multi_peaks.py DUMP.npz [DUMP.npz ...] [--plot DIR]

Reads the per-step dumps of diag_multi.py (--dump): for 100 held-out episodes, the belief's particle cloud at every
step, the true state and the exact posterior's P(x > 0), P(y > 0) (4000-particle filter with the true model).  The
true state is used only here.

As in diag_multi.py, an affine map latent -> position is fitted by least squares from the cloud MEAN to the true
position on the training episodes (0-69) at steps where the exact posterior is sure of both signs, and every
particle is mapped with it.  Statistics are on the test episodes (70-99), per axis, pooled over the two axes, in two
bins of the exact posterior's sign balance  bal = min(P(x > 0), P(x < 0)):  sure  bal < 0.05,  ambiguous  bal >= 0.2.

  |Pc-Pe|     mean |cloud P(x > 0) - exact P(x > 0)|  (cloud P = weighted share of mapped particles with x > 0)
  both        share of steps whose cloud puts >= 15 % of its mass on each side of 0
  split       share of steps whose cloud is two groups in the latent: weighted 2-means, centre distance / pooled
              within-group rms >= 5 and the lighter group >= 15 % (diag_multi.split_latent)
  mirror      among the split steps: share whose two mapped group centres lie on opposite sides of 0 on this axis,
              i.e. the two groups are the two mirror hypotheses +|x| and -|x|
  mass err    among the mirror splits: mean |mass of the group on the x > 0 side - exact P(x > 0)|
  corr        correlation of cloud P and exact P over all test steps that are not sure (bal >= 0.05)

A belief whose two peaks are the two hypotheses shows, in the ambiguous bin, split and mirror near 1 and a small
mass err; in the sure bin, split near 0.  --plot DIR draws, for latent-2 runs, the mapped clouds at the eight most
ambiguous test steps (true state, its mirror image on the ambiguous axis, exact and cloud P(x > 0)).
"""
import sys
from pathlib import Path

import numpy as np

SPLIT_RATIO, SPLIT_MASS, BOTH, SURE, AMBIGUOUS = 5.0, 0.15, 0.15, 0.05, 0.2


def two_means(p, w, iters=20):
    """Weighted 2-means in the latent, started from the extremes of the first principal axis (diag_multi.split_latent).

    Returns (centre distance / pooled rms, the two group masses, the two centres)."""

    w = w / w.sum()
    c = p - (w[:, None] * p).sum(0)
    axis = np.linalg.svd(c * np.sqrt(w)[:, None], full_matrices=False)[2][0] if p.shape[1] > 1 else np.ones(1)
    proj = c @ axis
    centres = np.stack([p[np.argmin(proj)], p[np.argmax(proj)]]).astype(np.float64)
    for _ in range(iters):
        lab = ((p[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
        for j in range(2):
            if w[lab == j].sum() > 0:
                centres[j] = (w[lab == j, None] * p[lab == j]).sum(0) / w[lab == j].sum()
    lab = ((p[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
    sse = (w * ((p - centres[lab]) ** 2).sum(1)).sum()
    mass = np.array([w[lab == 0].sum(), w[lab == 1].sum()])
    return np.linalg.norm(centres[0] - centres[1]) / np.sqrt(max(sse, 1e-12)), mass, centres


def analyse(path, plot_dir=None):
    d = np.load(path)
    ep, pos, states = d["ep"], d["pos"], d["states"]
    clouds, weights = d["clouds"].astype(np.float64), d["weights"].astype(np.float64)
    weights = weights / weights.sum(1, keepdims=True)
    episodes = int(ep.max()) + 1
    cmean = np.einsum("nk,nkd->nd", weights, clouds)
    sure = np.all(np.minimum(pos, 1 - pos) < SURE, axis=1)
    train, test = ep < int(0.7 * episodes), ep >= int(0.7 * episodes)
    a = np.concatenate([cmean, np.ones((len(cmean), 1))], 1)
    W = np.linalg.lstsq(a[train & sure], states[train & sure], rcond=None)[0]            # [D + 1, 2]
    rows = test & sure
    fit_r2 = 1 - ((a[rows] @ W - states[rows]) ** 2).sum() / ((states[rows] - states[rows].mean(0)) ** 2).sum()
    mapped = np.einsum("nkd,de->nke", clouds, W[:-1]) + W[-1]                              # [N, K, 2]
    pc = np.einsum("nk,nke->ne", weights, (mapped > 0).astype(np.float64))                 # cloud P(x_d > 0)
    bal_e = np.minimum(pos, 1 - pos)
    idx = np.where(test)[0]
    ratio, mass, centre = np.zeros(len(pos)), np.zeros((len(pos), 2)), np.zeros((len(pos), 2, 2))
    for i in idx:
        r, m, c = two_means(clouds[i], weights[i])
        ratio[i], mass[i] = r, m
        centre[i] = np.concatenate([c, np.ones((2, 1))], 1) @ W                           # mapped group centres
    split = (ratio >= SPLIT_RATIO) & (mass.min(1) >= SPLIT_MASS)

    name = Path(path).stem
    D, K = clouds.shape[2], clouds.shape[1]
    ret = float(d["ret"]) if "ret" in d.files else float("nan")
    print(f"== {name}  (latent {D}, K {K})  return {ret:.1f}  map R2 on sure test steps {fit_r2:.2f}")
    for label, lo, hi in (("sure", 0.0, SURE), ("ambiguous", AMBIGUOUS, 0.5 + 1e-9)):
        err, both, spl, mirror, merr = [], [], [], [], []
        for i in idx:
            for ax in range(2):
                if not (lo <= bal_e[i, ax] < hi):
                    continue
                err.append(abs(pc[i, ax] - pos[i, ax]))
                both.append(min(pc[i, ax], 1 - pc[i, ax]) >= BOTH)
                spl.append(split[i])
                if split[i]:
                    opposite = centre[i, 0, ax] * centre[i, 1, ax] < 0
                    mirror.append(opposite)
                    if opposite:
                        positive = 0 if centre[i, 0, ax] > 0 else 1
                        merr.append(abs(mass[i, positive] - pos[i, ax]))
        n = len(err)
        if not n:
            print(f"   {label:9s} none")
            continue
        cell = (f"   {label:9s} (n {n:4d}): |Pc-Pe| {np.mean(err):.2f}  both {np.mean(both):.2f}  split {np.mean(spl):.2f}"
                f"  mirror {np.mean(mirror):.2f} (of {len(mirror)})" if mirror else
                f"   {label:9s} (n {n:4d}): |Pc-Pe| {np.mean(err):.2f}  both {np.mean(both):.2f}  split {np.mean(spl):.2f}"
                f"  mirror - (no split)")
        if merr:
            cell += f"  mass err {np.mean(merr):.2f}"
        print(cell)
    # Necessary condition for peaks that are the mirror hypotheses: where the exact posterior is sure of a sign, the
    # cloud must say which.  Sign accuracy on the sure test steps of a quadratic least-squares read-out (trained on the
    # sure training steps) from the cloud mean, against the same read-out from the current input alone.
    def quad(x):
        x = (x - x[train].mean(0)) / (x[train].std(0) + 1e-9)
        cross = np.einsum("ni,nj->nij", x, x)[:, *np.triu_indices(x.shape[1])]
        return np.concatenate([x, cross, np.ones((len(x), 1))], 1)

    def sign_accuracy(features, ax):
        rows_ax = bal_e[:, ax] < SURE
        target = np.sign(states[:, ax])
        fit = train & rows_ax
        w = np.linalg.lstsq(features[fit], target[fit], rcond=None)[0]
        held = test & rows_ax
        return float((np.sign(features[held] @ w) == target[held]).mean())

    feats = {"cloud mean": quad(cmean)}
    if "obs" in d.files:
        feats["current input"] = quad(d["obs"].astype(np.float64))
    print("   sign on sure steps  " + " | ".join(
        f"{k}: x {sign_accuracy(f, 0):.2f} y {sign_accuracy(f, 1):.2f}" for k, f in feats.items()))
    open_rows = np.repeat(test[:, None], 2, 1) & (bal_e >= SURE)
    if open_rows.sum() > 2:
        if np.std(pc[open_rows]) < 1e-9:
            print(f"   corr(cloud P, exact P): cloud P is constant on the {int(open_rows.sum())} not-sure steps", flush=True)
        else:
            corr = np.corrcoef(pc[open_rows], pos[open_rows])[0, 1]
            print(f"   corr(cloud P, exact P) on {int(open_rows.sum())} not-sure steps: {corr:.2f}", flush=True)

    if plot_dir is not None and D == 2:
        plot(Path(plot_dir) / f"{name}.png", name, idx, bal_e, mapped, weights, states, pos, pc, split, centre)


def plot(out, name, idx, bal_e, mapped, weights, states, pos, pc, split, centre):
    try:
        import matplotlib
    except ImportError:
        print("   (no matplotlib: figure skipped)")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    score = bal_e[idx].max(1)
    pick = idx[np.argsort(-score, kind="stable")[:8]]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for axis, i in zip(axes.ravel(), pick):
        ax = int(np.argmax(bal_e[i]))
        mirror = states[i].copy()
        mirror[ax] = -mirror[ax]
        axis.scatter(mapped[i, :, 0], mapped[i, :, 1], s=400 * weights[i], c="tab:blue", alpha=0.7, label="particles")
        axis.scatter(*states[i], marker="*", s=220, c="black", label="true")
        axis.scatter(*mirror, marker="*", s=220, facecolors="none", edgecolors="black", label="mirror image")
        if split[i]:
            axis.scatter(centre[i, :, 0], centre[i, :, 1], marker="x", s=90, c="tab:red", label="group centres")
        axis.axvline(0, c="0.8", lw=0.8)
        axis.axhline(0, c="0.8", lw=0.8)
        axis.set_title(f"P({'xy'[ax]}>0): exact {pos[i, ax]:.2f} / cloud {pc[i, ax]:.2f}", fontsize=9)
        axis.set_aspect("equal", adjustable="datalim")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle(f"{name}: mapped particle clouds at the most ambiguous test steps", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"   figure {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    plot_dir = None
    if "--plot" in args:
        plot_dir = args[args.index("--plot") + 1]
        del args[args.index("--plot") : args.index("--plot") + 2]
    for p in args:
        analyse(p, plot_dir)

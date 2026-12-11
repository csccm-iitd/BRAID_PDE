"""Figure: one BRAID model traces both Bratu 1D branches across the parameter range.

Left: bifurcation diagram, max u against λ. Exact branches (ink) with BRAID's
per-branch posterior mean and 90% band (temperature fitted on held-out λ), over the
training range [1.5, 3.0] and outside it on both sides (shaded), up to the fold λ_c.
Right: decoded fields at three λ with their bands (top) and, on a log scale, the error
of each mean against its band's half-width (bottom), where the band is visible.

    python scripts/figures/bratu1d_bifurcation.py [--web] [--run RUN]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.physics.bratu import bratu1d_exact  # noqa: E402
from braid.toy.bratu_manifold import branch_thetas, fold  # noqa: E402
from braid.train.trainer import build  # noqa: E402
from braid.viz import style  # noqa: E402


def load(run):
    rec = json.load(open(run + '.json'))
    torch.set_default_dtype(torch.float32)
    problem, model = build(rec['config'])
    model.load_state_dict(torch.load(run + '.pt', map_location='cpu'))
    model.eval()
    return problem, model, rec


@torch.no_grad()
def branch_stats(problem, model, lam, x, n=128):
    pred = model.predict(problem.to_eta(lam)[0], x, n=n)
    out = []
    for k in range(model.K):
        u = pred['u'][pred['branch'] == k][..., 0].numpy()
        out.append((u.mean(0), u.std(0), u.max(1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    ap.add_argument('--run', default='runs/final/bratu1d/b1d_s0')
    a = ap.parse_args()
    style.use('web' if a.web else 'paper', palette='ember')
    problem, model, rec = load(a.run)
    T = rec['calibration'].get('T', 1.0)                      # held-out temperature (median)
    lo, hi = problem.param_range
    lam_c, _ = fold()
    x = problem.evaluation_points(200)

    fig = style.figure('text', height=2.75)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.6, 1, 1, 1], height_ratios=[1.6, 1])
    ax = fig.add_subplot(gs[:, 0])
    axf = [fig.add_subplot(gs[0, j]) for j in (1, 2, 3)]
    axe = [fig.add_subplot(gs[1, j], sharex=axf[j - 1]) for j in (1, 2, 3)]

    # exact bifurcation curve, parametrised by θ
    th = np.linspace(0.05, 14, 600)
    lam_curve = th ** 2 / (2 * np.cosh(th / 4) ** 2)
    umax_curve = 2 * np.log(np.cosh(th / 4))
    ax.plot(lam_curve, umax_curve, color=style.INK, lw=0.8, zorder=1)
    for a0, a1 in ((0.7, lo), (hi, lam_c)):                  # outside the training range
        ax.axvspan(a0, a1, color=style.GRID, alpha=0.7, lw=0, zorder=0)
        ax.text(0.5 * (a0 + a1), 3.9 if a0 >= hi else 1.9, 'beyond\ntraining', ha='center', va='top',
                fontsize=style.small(), color=style.INK_2)

    lams = np.linspace(0.8, 3.45, 34)
    stats = [branch_stats(problem, model, lam, x, n=64) for lam in lams]
    for k in range(2):
        m = np.array([s[k][2].mean() for s in stats])
        sd = np.array([s[k][2].std() for s in stats]) * T
        ax.fill_between(lams, m - style.Z90 * sd, m + style.Z90 * sd, color=style.BRANCH[k], alpha=0.25, lw=0)
        ax.plot(lams, m, color=style.BRANCH[k], lw=1.3)
    ax.set_xlim(0.7, 3.6)
    ax.set_ylim(0, 4.0)
    style.few_ticks(ax, 4, 4)
    style.grid(ax)
    ax.set_xlabel(r'$\lambda$')
    ax.set_ylabel(r'$\max_x u$')
    ax.set_title('Bifurcation diagram')

    for axx, ex, lam in zip(axf, axe, (1.5, 2.5, 3.3), strict=True):
        exact = {br: bratu1d_exact(lam, br, x.double())[:, 0].numpy() for br in ('lower', 'upper')}
        for k, (mu, sd, _) in enumerate(branch_stats(problem, model, lam, x)):
            half = style.Z90 * T * sd
            axx.fill_between(x[:, 0], mu - half, mu + half, color=style.BRANCH[k], alpha=0.25, lw=0)
            axx.plot(x[:, 0], mu, color=style.BRANCH[k])
            near = min(exact.values(), key=lambda u: np.abs(u - mu).max())   # its branch
            ex.fill_between(x[:, 0], 1e-8, half, color=style.BRANCH[k], alpha=0.12, lw=0)
            ex.plot(x[:, 0], half, color=style.BRANCH[k], lw=0.6, ls=(0, (2, 1.2)))
            ex.plot(x[:, 0], np.abs(mu - near), color=style.BRANCH[k], lw=0.9)
        for u in exact.values():
            axx.plot(x[:, 0], u, color=style.INK, lw=0.6, ls='--')
        axx.set_ylim(0, 3.6)
        style.few_ticks(axx, 3, 3)
        style.grid(axx)
        axx.tick_params(labelbottom=False)
        axx.set_title(rf'$\lambda={lam:g}$' + (r' (out of range)' if lam > hi else ''))
        ex.set_yscale('log')
        ex.set_ylim(1e-5, 1)
        ex.set_yticks([1e-4, 1e-2, 1])
        style.grid(ex)
        ex.set_xlabel(r'$x$')
        if axx is not axf[0]:
            axx.set_yticklabels([])
            ex.set_yticklabels([])
    axf[0].set_ylabel(r'$u(x)$')
    axe[0].set_ylabel('error')

    handles = [Line2D([], [], color=style.BRANCH[0]), Line2D([], [], color=style.BRANCH[1]),
               Patch(fc=style.MUTED, alpha=0.35, ec='none'),
               Line2D([], [], color=style.INK, lw=0.7, ls='--')]
    style.legend_below(fig, handles, ['lower branch (BRAID)', 'upper branch (BRAID)',
                                      r'90\% band (bottom: half-width)', 'exact solution'])
    style.save(fig, 'figures/bratu1d_bifurcation' + ('_web' if a.web else ''))
    print('saved figures/bratu1d_bifurcation; held-out T =', round(T, 2))


if __name__ == '__main__':
    main()

"""Figure: Allen–Cahn, the mirror pair ±u_1 from one model across ε.

Top: posterior mean and 90% band (held-out temperature) of both branches against the exact
solutions, at three values of ε; the transition layers sharpen as ε decreases. Bottom (log
scale): the error of each mean against its band's half-width, so the band is visible where it
is far thinner than the field.

    python scripts/figures/allen_cahn_branches.py [--web] [--run RUN]
"""
import argparse
import json
import os
import sys

import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.train.trainer import build  # noqa: E402
from braid.viz import style  # noqa: E402

EPS = (0.005, 0.01, 0.02)               # increasing, as in the parameter range


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    ap.add_argument('--run', default='runs/final/allen_cahn1d/ac_s0')
    ap.add_argument('--column', action='store_true', help='one-column version (AAAI 3.3 in), two ε')
    a = ap.parse_args()
    eps_list = (0.005, 0.02) if a.column else EPS
    style.use('web' if a.web else 'paper', palette='ember')
    rec = json.load(open(a.run + '.json'))
    torch.set_default_dtype(torch.float32)
    problem, model = build(rec['config'])
    model.load_state_dict(torch.load(a.run + '.pt', map_location='cpu'))
    model.eval()
    T = rec['calibration'].get('T', 1.0)
    x = problem.evaluation_points(300)

    fig = style.figure('column', height=2.9) if a.column else style.figure('text', height=2.6)
    grid = fig.subplots(2, len(eps_list), sharex='col', height_ratios=[1.6, 1])
    axes, errs = grid[0], grid[1]
    for ax, ex, eps in zip(axes, errs, eps_list, strict=True):
        with torch.no_grad():
            pred = model.predict(problem.to_eta(eps)[0], x, n=128)
        refs = problem.references(eps)
        mid = x.shape[0] // 2
        pick = {'-1': int(min(range(model.K), key=lambda k: float(pred['u'][pred['branch'] == k][:, mid, 0].mean()))),}
        for k in range(model.K):
            u = pred['u'][pred['branch'] == k][..., 0].numpy()
            mu, sd = u.mean(0), u.std(0) * T
            ax.fill_between(x[:, 0], mu - style.Z90 * sd, mu + style.Z90 * sd, color=style.BRANCH[k], alpha=0.25, lw=0)
            ax.plot(x[:, 0], mu, color=style.BRANCH[k], lw=1.1, marker='os'[k], ms=3.2, mfc='white',
                    mec=style.BRANCH[k], mew=0.8, markevery=(15, 30))
            exact = refs['-1' if k == pick['-1'] else '+1'](x)[:, 0].numpy()
            ex.fill_between(x[:, 0], 1e-8, style.Z90 * sd, color=style.BRANCH[k], alpha=0.12, lw=0)
            ex.plot(x[:, 0], style.Z90 * sd, color=style.BRANCH[k], lw=0.6, ls=(0, (2, 1.2)))
            ex.plot(x[:, 0], abs(mu - exact), color=style.BRANCH[k], lw=0.9)
        for name in ('-1', '+1'):
            ax.plot(x[:, 0], refs[name](x)[:, 0], color=style.INK, lw=0.6, ls='--')
        ax.axhline(0, color=style.MUTED, lw=0.5)
        ax.set_ylim(-1.15, 1.15)
        style.few_ticks(ax, 3, 3)
        style.grid(ax)
        ax.set_title(rf'$\varepsilon={eps:g}$')
        ex.set_yscale('log')
        ex.set_ylim(1e-5, 1)
        ex.set_yticks([1e-4, 1e-2, 1])
        style.grid(ex)
        ex.set_xlabel(r'$x$')
        if ax is not axes[0]:
            ax.set_yticklabels([])
            ex.set_yticklabels([])
    axes[0].set_ylabel(r'$u(x)$')
    errs[0].set_ylabel('error')
    handles = [Line2D([], [], color=style.BRANCH[0], marker='o', mfc='white', ms=3.2),
               Line2D([], [], color=style.BRANCH[1], marker='s', mfc='white', ms=3.2),
               Patch(fc=style.MUTED, alpha=0.35, ec='none'),
               Line2D([], [], color=style.INK, lw=0.7, ls='--')]
    style.legend_below(fig, handles, [r'$-u_1$', r'$+u_1$', r'90\% band (bottom: half-width)', 'exact'],
                       ncol=2 if a.column else 4)
    style.save(fig, 'figures/allen_cahn_branches' + ('_col' if a.column else '') + ('_web' if a.web else ''))
    print('saved figures/allen_cahn_branches')


if __name__ == '__main__':
    main()

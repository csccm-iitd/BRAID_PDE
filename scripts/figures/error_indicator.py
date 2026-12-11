"""Figure: the Newton correction as an error indicator, Bratu 1D, five seeds.
Each point is one (λ, branch, seed) cell inside the training range. x: the true relative L²
error of BRAID's predicted mean; y: the indicator. Panels: the field change of one
Gauss–Newton step, evaluated on a grid finer than training (400 points) and on the 64
training points; the spread of a five-seed ensemble; BRAID's own sample spread. An
indicator that ranks the error puts the points on a rising curve.
    python scripts/figures/error_indicator.py [--web] [--cells DIR]
"""
import argparse
import os
import sys

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.viz import style  # noqa: E402

PANELS = (('m400', 'bias', 'Newton correction\n(400-point grid)'),
          ('m64', 'bias', 'Newton correction\n(64 training points)'),
          ('m64', 'ens', 'Five-seed ensemble\nspread'),
          ('m64', 'own', "BRAID's sample\nspread"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    ap.add_argument('--cells', default='runs/final/bratu1d')
    ap.add_argument('--column', action='store_true', help='one-column version (AAAI 3.3 in), 2 x 2 panels')
    a = ap.parse_args()
    style.use('web' if a.web else 'paper', palette='ember')
    cells = {m: [c for c in np.load(os.path.join(a.cells, f'error_indicator_{m}.npy'), allow_pickle=True)
                 if c['train'] and not c['lost']] for m in ('m64', 'm400')}
    if a.column:
        fig = style.figure('column', height=3.4)
        axes = fig.subplots(2, 2).flatten()
    else:
        fig = style.figure('text', height=2.0)
        axes = fig.subplots(1, len(PANELS))
    for i, (ax, (m, key, title)) in enumerate(zip(axes, PANELS, strict=True)):
        for k, name in enumerate(('lower', 'upper')):
            pts = [(c['err'], c[key]) for c in cells[m] if c['ref'] == name and np.isfinite(c[key])]
            e, v = np.array(pts).T
            ax.scatter(e, v, s=9, color=style.BRANCH[k], alpha=0.75, lw=0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(title)
        if not a.column or i >= 2:
            ax.set_xlabel('true error')
        style.grid(ax)
    axes[0].set_ylabel('indicator')
    if a.column:
        axes[2].set_ylabel('indicator')
    handles = [Line2D([], [], ls='', marker='o', color=style.BRANCH[k]) for k in range(2)]
    style.legend_below(fig, handles, ['lower branch', 'upper branch'])
    style.save(fig, 'figures/error_indicator' + ('_col' if a.column else '') + ('_web' if a.web else ''))
    print('saved figures/error_indicator')


if __name__ == '__main__':
    main()

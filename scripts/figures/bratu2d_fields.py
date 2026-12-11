"""Figure: Bratu 2D, both branches from one model at one parameter value.

Rows: lower and upper branch (with the posterior branch weight ρ). Columns: the reference
solution, the predicted posterior mean (same colour scale and contour levels), its
absolute error, and the posterior standard deviation (held-out temperature applied).

    python scripts/figures/bratu2d_fields.py [--web] [--run RUN] [--lam 6.0]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.viz import style  # noqa: E402
from braid.viz.runs import branches_at, load_run  # noqa: E402

TITLES = ('Reference', 'Predicted mean', 'Absolute error', 'Predictive s.d.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    ap.add_argument('--run', default='runs/final/bratu2d/b2d_s0')
    ap.add_argument('--lam', type=float, default=6.0)
    a = ap.parse_args()
    style.use('web' if a.web else 'paper', palette='ember')
    problem, model, rec = load_run(a.run)
    T = rec['calibration'].get('T', 1.0)
    n = 81
    x = problem.evaluation_points(n)
    g = np.linspace(0.02, 0.98, n)
    refs = {k: f(x)[:, 0].numpy() for k, f in problem.references(a.lam).items()}
    bs = sorted(branches_at(problem, model, a.lam, x), key=lambda b: b.ref)

    fig = style.figure('text', height=3.2)
    axes = fig.subplots(2, 4)
    for i, b in enumerate(bs):
        y = refs[b.ref]
        levels = np.linspace(0, y.max(), 6)[1:-1]
        hi = float(max(y.max(), b.mu.max()))
        panels = ((y, 'field', (0.0, hi)), (b.mu, 'field', (0.0, hi)),
                  (np.abs(b.mu - y), 'error', None), (T * b.sd, 'std', None))
        for j, (f, role, lim) in enumerate(panels):
            ax = axes[i, j]
            img = f.reshape(n, n).T
            kw = dict(vmin=lim[0], vmax=lim[1]) if lim else {}
            im = ax.imshow(img, origin='lower', extent=(0, 1, 0, 1), cmap=style.role_cmap(role),
                           interpolation='bilinear', **kw)
            if role == 'field':
                ax.contour(g, g, img, levels=levels, colors='white', linewidths=0.45, alpha=0.8)
            style.bare(ax)
            style.colorbar(fig, im, ax)
            if i == 0:
                ax.set_title(TITLES[j])
        axes[i, 0].set_ylabel(rf'{b.ref}, $\rho = {b.rho:.2f}$')
    style.save(fig, 'figures/bratu2d_fields' + ('_web' if a.web else ''))
    print('saved figures/bratu2d_fields; held-out T =', round(T, 2))


if __name__ == '__main__':
    main()

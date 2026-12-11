"""Figure: the model towards and past a fold, Bratu 1D and 2D, with Newton's method as the check.

Top: exact solution curve and BRAID's predicted u_max of each component (shaded: beyond training,
darker: past the fold, where no solution exists). Bottom: Newton iterations to refine the
prediction (median over seeds); past the fold they run out. Reads the JSON of
scripts/fold_study.py; seeds whose components share one branch are left out of the top row.

    python scripts/figures/fold_behaviour.py [--web]
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.viz import style  # noqa: E402

PANELS = (('bratu1d', 'Bratu 1D', 3.0, 3.5138, 3.85), ('bratu2d', 'Bratu 2D', 6.5, 6.8076, 7.05))
ZOOM = {'bratu1d': (1.4, 3.85), 'bratu2d': (2.9, 7.05)}


def exact_1d():
    th = np.linspace(0.05, 14, 800)
    return th ** 2 / (2 * np.cosh(th / 4) ** 2), 2 * np.log(np.cosh(th / 4))


def exact_2d(n=63):
    """Pseudo-arclength continuation of the 5-point Laplacian on the unit square."""
    h = 1 / (n + 1)
    e = np.ones(n)
    T = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1]) / h ** 2
    A = (sp.kron(T, sp.eye(n)) + sp.kron(sp.eye(n), T)).tocsc()
    N, u, lam, ds = n * n, np.zeros(n * n), 0.5, 0.015
    for _ in range(20):
        u -= sl.spsolve(A + sp.diags(lam * np.exp(u)), A @ u + lam * np.exp(u))
    du = sl.spsolve(A + sp.diags(lam * np.exp(u)), -np.exp(u))
    s = 1 / np.sqrt(du @ du / N + 1)
    tu, tl, out = du * s, s, []
    while u.max() < 4.4:
        u0, l0 = u.copy(), lam
        u, lam = u0 + ds * tu, l0 + ds * tl
        for _ in range(12):
            J = (A + sp.diags(lam * np.exp(u))).tocsc()
            f, g = A @ u + lam * np.exp(u), (u - u0) @ tu / N + (lam - l0) * tl - ds
            a, b = sl.spsolve(J, -f), sl.spsolve(J, -np.exp(u))
            dl = (-g - a @ tu / N) / (b @ tu / N + tl)
            u, lam = u + a + dl * b, lam + dl
            if np.abs(f).max() < 1e-9:
                break
        du, dl = (u - u0) / ds, (lam - l0) / ds
        s = 1 / np.sqrt(du @ du / N + dl * dl)
        tu, tl = du * s, dl * s
        out.append((lam, u.max()))
    return np.array(out).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    ap.add_argument('--column', action='store_true', help='one-column version (AAAI 3.3 in)')
    a = ap.parse_args()
    style.use('web' if a.web else 'paper', palette='ember')
    fig = style.figure('column', height=3.3) if a.column else style.figure('text', height=3.0)
    ms = 2.6 if a.column else 3.5
    axes = fig.subplots(2, 2, sharex='col', height_ratios=[1.7, 1])
    curves = {'bratu1d': exact_1d(), 'bratu2d': exact_2d()}
    for j, (name, title, hi, lam_c, right) in enumerate(PANELS):
        cells = json.load(open(f'runs/final/{name}/fold_study.json'))
        ax, axn = axes[:, j]
        ax.plot(*curves[name], color=style.INK, lw=0.9, zorder=1)
        lo = ZOOM[name][0]
        seeds = sorted({c['seed'] for c in cells})
        lams = sorted({c['lam'] for c in cells})
        kept = [s for s in seeds
                if abs(np.diff([c['umax'] for c in cells if c['seed'] == s and c['lam'] == hi])[0]) > 0.3]
        print(title, 'seeds with both branches:', len(kept), 'of', len(seeds))
        for b in (0, 1):
            pick = np.argmin if b == 0 else np.argmax
            m = [np.mean([[c['umax'] for c in cells if c['seed'] == s and c['lam'] == q][pick([c['umax'] for c in cells if c['seed'] == s and c['lam'] == q])]
                          for s in kept]) for q in lams]
            ax.plot(lams, m, 'o', color=style.BRANCH[b], ms=ms, mec='white', mew=0.4, zorder=3)
        its = [np.median([c['iterations'] for c in cells if c['lam'] == q]) for q in lams]
        axn.plot(lams, its, 'o-', color=style.INK, ms=0.85 * ms, lw=0.9)
        for q, i in zip(lams, its, strict=True):
            print(f'  λ {q:g}: median Newton iterations {i:g}')
        for x in (ax, axn):
            x.axvspan(hi, lam_c, color=style.GRID, alpha=0.7, lw=0, zorder=0)
            x.axvspan(lam_c, right, color=style.MUTED, alpha=0.6, lw=0, zorder=0)
            x.set_xlim(lo, right)
            style.grid(x)
        ax.set_ylim(0, 4.3)
        ax.set_title(title)
        axn.set_xlabel(r'$\lambda$')
        axn.set_ylim(0, 55)
    axes[0, 0].set_ylabel(r'$\max_x u$')
    axes[1, 0].set_ylabel('Newton its.' if a.column else 'Newton iterations')
    if a.column:
        for ax in axes.flat:
            style.few_ticks(ax, 3, 3)
    handles = [Line2D([], [], ls='none', marker='o', color=style.BRANCH[0], ms=4.5, mec='white'),
               Line2D([], [], ls='none', marker='o', color=style.BRANCH[1], ms=4.5, mec='white'),
               Line2D([], [], color=style.INK, lw=0.9),
               Line2D([], [], color=style.INK, lw=0.9, marker='o', ms=3.0),
               Patch(fc=style.GRID, alpha=0.7, ec='none'), Patch(fc=style.MUTED, alpha=0.6, ec='none')]
    if a.column:  # three short columns fit 3.3 in; the full labels do not
        style.legend_below(fig, handles, ['lower', 'upper', 'exact', 'Newton its.', 'beyond training',
                                          'past the fold'], ncol=3)
    else:
        style.legend_below(fig, handles, ['lower (BRAID)', 'upper (BRAID)', 'exact',
                                          'Newton its. (median)', 'beyond training', 'past the fold'],
                           ncol=3)
    style.save(fig, 'figures/fold_behaviour' + ('_col' if a.column else '') + ('_web' if a.web else ''))
    print('saved figures/fold_behaviour')


if __name__ == '__main__':
    main()

"""Figure: the theory, computed exactly on the two-branch manifold.

Branch weight: the exact weights converge to the Laplace limit
ρ*_k ∝ Π(z_k) det(H_k)^{-1/2} as β grows (Theorem 4.3).
Barrier: the energy barrier between the branches is positive and closes at the
fold (Proposition 4.1).
Branch shape: at moderate β each branch is curved, so its Laplace (Gaussian)
component is only a local picture.

    python scripts/figures/theory_curves.py [--web]
"""
import argparse
import os
import sys

import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.toy.bratu_manifold import BratuManifold, Grid, fold  # noqa: E402
from braid.viz import style  # noqa: E402

LO, HI = (-1.7, -2.4), (1.2, 2.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    a = ap.parse_args()
    style.use('web' if a.web else 'paper', palette='ember')
    fs = style.small()

    fig = style.figure('text', height=2.1)
    ax_w, ax_b, ax_s = fig.subplots(1, 3)

    # branch weight vs inverse temperature
    betas = np.logspace(-0.5, 5, 36)
    for lam, ls in ((3.0, '-'), (3.4, (0, (3, 1.5)))):
        mm = BratuManifold(lam=lam)
        gg = Grid(mm, lo=(-2.5, -3.0), hi=(2.0, 3.0), n=301)
        up = np.array([gg.exact(b)['rho'][1] for b in betas])
        ax_w.axhline(mm.laplace_weights()[1], color=style.MUTED, lw=0.6, ls='--')
        ax_w.plot(betas, up, color=style.BRANCH[1], ls=ls)
    ax_w.set_xscale('log')
    ax_w.set_xticks([1, 1e2, 1e4])
    style.few_ticks(ax_w, 0, 4)
    style.grid(ax_w)
    ax_w.set_xlabel(r'Inverse temperature $\beta$')
    ax_w.set_ylabel(r'Upper-branch weight $\rho_\beta$')
    ax_w.set_title('Branch weight')

    # barrier vs Bratu parameter
    lam_c, _ = fold()
    lams = np.concatenate([np.linspace(1.0, 3.3, 12), np.linspace(3.35, lam_c - 1e-3, 6)])
    bar = [Grid(BratuManifold(lam=lam), lo=(-3.5, -3.0), hi=(2.5, 3.0), n=301).barrier()
           for lam in lams]
    ax_b.plot(lams, bar, color=style.INK)
    ax_b.axvline(lam_c, color=style.MUTED, lw=0.6, ls=':')
    ax_b.text(lam_c - 0.05, max(bar), r'$\lambda_c$', ha='right', va='top', fontsize=fs,
              color=style.INK_2)
    ax_b.set_ylim(bottom=0)
    ax_b.set_xticks([1, 2, 3])
    style.few_ticks(ax_b, 0, 3)
    style.grid(ax_b)
    ax_b.set_xlabel(r'Bratu parameter $\lambda$')
    ax_b.set_ylabel(r'Barrier $\delta(\lambda)$')
    ax_b.set_title('Branch separation')

    # exact branch vs Laplace ellipses
    m = BratuManifold(lam=3.0)
    g = Grid(m, lo=LO, hi=HI, n=401)
    b = 3.0
    p = g.density(b).numpy()
    lv = p.max() * np.array([0.05, 0.25, 0.6, 1.01])
    ax_s.contourf(g.z2.numpy(), g.z1.numpy(), p, levels=lv,
                  colors=[style.P.density[1], style.P.density[2], style.P.density[4]])
    for k, z in enumerate(m.minima().numpy()):
        H = m.hessian(torch.tensor(z)).numpy() * b + np.eye(2)       # precision of p_β at z_k
        cov = np.linalg.inv(H)[::-1, ::-1]                            # (z2, z1) order
        ev, V = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
        ax_s.add_patch(Ellipse((z[1], z[0]), 4 * np.sqrt(ev[1]), 4 * np.sqrt(ev[0]), angle=ang,
                               fill=False, ec=style.BRANCH[k], lw=0.9, ls='--'))
        ax_s.plot(z[1], z[0], marker='*', ms=6, color=style.BRANCH[k], mec='white', mew=0.5)
    ax_s.set_xlim(LO[1], HI[1])
    ax_s.set_ylim(LO[0], HI[0])
    style.bare(ax_s)
    ax_s.set_xlabel(r'$z_2$')
    ax_s.set_ylabel(r'$z_1$')
    ax_s.set_title(rf'Branch shape, $\beta={b:g}$')

    handles = [Line2D([], [], color=style.BRANCH[1]),
               Line2D([], [], color=style.BRANCH[1], ls=(0, (3, 1.5))),
               Line2D([], [], color=style.MUTED, ls='--', lw=0.8),
               Patch(fc=style.P.density[2], ec='none'),
               Line2D([], [], color=style.BRANCH[0], ls='--', lw=0.9)]
    style.legend_below(fig, handles, [r'$\lambda=3$', r'$\lambda=3.4$', r'Laplace limit $\rho^\ast$',
                                      'exact density', r'Laplace $2\sigma$ ellipse'])
    style.save(fig, 'figures/theory_curves' + ('_web' if a.web else ''))
    print('saved figures/theory_curves')


if __name__ == '__main__':
    main()

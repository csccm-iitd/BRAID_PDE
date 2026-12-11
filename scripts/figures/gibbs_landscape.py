"""Figure: BRAID's physics Gibbs target on an exact two-branch manifold.

Energy landscape over the 2-D latent with both exact Bratu branches, the Gibbs
density at three temperatures (it concentrates on the branches), and the decoded
branch fields.

    python scripts/figures/gibbs_landscape.py [--web]
"""
import argparse
import os
import sys

import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.toy.bratu_manifold import BratuManifold, Grid  # noqa: E402
from braid.viz import style  # noqa: E402

LAM = 3.0
BETAS = (1.0, 10.0, 100.0)
BAND_BETA = 10.0                          # temperature of the decoded bands
LO, HI = (-1.7, -2.4), (1.2, 2.4)          # (z1, z2) window


def star(ax, z, k, ms=7):
    ax.plot(z[1], z[0], marker='*', ms=ms, color=style.BRANCH[k], mec='white', mew=0.6, zorder=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    a = ap.parse_args()
    style.use('web' if a.web else 'paper', palette='ember')

    m = BratuManifold(lam=LAM)
    g = Grid(m, lo=LO, hi=HI, n=401)
    zs = m.minima().numpy()
    ext = (LO[1], HI[1], LO[0], HI[0])          # z2 horizontal, z1 vertical

    fig = style.figure('text', height=1.95)
    axes = fig.subplots(1, 5)

    ax = axes[0]
    E = np.log10(g.E.numpy() + 1e-6)
    ax.imshow(E, origin='lower', extent=ext, aspect='auto', cmap=style.cmap('energy'),
              vmin=-3, vmax=2.5)
    ax.contour(g.z2.numpy(), g.z1.numpy(), g.basin.numpy().astype(float), levels=[0.5],
               colors='white', linewidths=0.6, linestyles='--')
    for k, z in enumerate(zs):
        star(ax, z, k)
    style.bare(ax)
    ax.set_xlabel(r'$z_2$')
    ax.set_ylabel(r'$z_1$')
    ax.set_title(r'Energy $\log_{10} E$')

    for ax, b in zip(axes[1:4], BETAS, strict=True):
        ax.imshow(g.density(b).numpy() ** 0.5, origin='lower', extent=ext, aspect='auto',
                  cmap=style.cmap('density'))
        for k, z in enumerate(zs):
            star(ax, z, k, ms=6)
        style.bare(ax)
        ax.set_xlabel(r'$z_2$')
        ax.set_title(rf'Gibbs target, $\beta={b:g}$')

    # decoded branches: exact samples of p_β, split by basin, as mean ± 2 sd bands
    ax = axes[4]
    x = torch.linspace(0, 1, 200, dtype=torch.float64)
    torch.manual_seed(0)
    P = g.sample_exact(BAND_BETA, 8000)
    lab = g.basin_of(P)
    for k, z in enumerate(zs):
        u = m.field(P[lab == k], x).numpy()
        mu, sd = u.mean(0), u.std(0)
        ax.fill_between(x, mu - 2 * sd, mu + 2 * sd, color=style.BRANCH[k], alpha=0.22, lw=0)
        ax.plot(x, mu, color=style.BRANCH[k])
        ax.plot(x, m.field(torch.tensor(z)[None], x)[0], color=style.INK, lw=0.7, ls='--')
    ax.set_box_aspect(1)
    style.few_ticks(ax, 3, 3)
    style.grid(ax)
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$u(x)$')
    ax.set_title(rf'Branches, $\beta={BAND_BETA:g}$')

    handles = [Line2D([], [], color=style.BRANCH[k], marker='*', ms=7, mec='white', lw=1.2)
               for k in range(2)]
    handles += [Patch(fc=style.MUTED, alpha=0.35, ec='none'),
                Line2D([], [], color=style.INK, lw=0.7, ls='--')]
    style.legend_below(fig, handles, ['lower branch', 'upper branch',
                                      r'95\% band (mean $\pm 2$ sd)', 'exact solution'])
    style.save(fig, 'figures/gibbs_landscape' + ('_web' if a.web else ''))
    print('saved figures/gibbs_landscape')


if __name__ == '__main__':
    main()

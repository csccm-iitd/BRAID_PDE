"""Animation: the physics Gibbs target condenses onto the branches as β grows.

Left: exact density p_β on the two-branch manifold. Right: the upper-branch weight
ρ_β with the Laplace limit of Theorem 4.3; the marker follows the current β.
Writes docs/assets/beta_sweep.gif (and an mp4-free fallback: the GIF loops).

    python scripts/animations/beta_sweep.py
"""
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.toy.bratu_manifold import BratuManifold, Grid  # noqa: E402
from braid.viz import style  # noqa: E402

LO, HI = (-1.7, -2.4), (1.2, 2.4)


def main(n_frames=48, out='docs/assets/beta_sweep.gif'):
    style.use('web', palette='ember')
    m = BratuManifold(lam=3.0)
    g = Grid(m, lo=LO, hi=HI, n=301)
    gw = Grid(m, lo=(-2.5, -3.0), hi=(2.0, 3.0), n=251)
    zs = m.minima().numpy()
    betas = np.logspace(-0.5, 2.5, n_frames)
    curve_b = np.logspace(-0.5, 2.5, 60)
    curve_w = np.array([gw.exact(b)['rho'][1] for b in curve_b])
    star = m.laplace_weights()[1]
    frames = []
    for b in list(betas) + [betas[-1]] * 10:                  # hold the last frame
        fig = plt.figure(figsize=(8.4, 3.4))
        ax, axw = fig.subplots(1, 2, width_ratios=[1, 1.25])
        ax.imshow(g.density(b).numpy() ** 0.5, origin='lower', extent=(LO[1], HI[1], LO[0], HI[0]),
                  aspect='auto', cmap=style.cmap('density'))
        for k, z in enumerate(zs):
            ax.plot(z[1], z[0], marker='*', ms=10, color=style.BRANCH[k], mec='white', mew=0.8)
        style.bare(ax)
        ax.set_title(rf'Gibbs target, $\beta = {b:.1f}$')
        axw.plot(curve_b, curve_w, color=style.BRANCH[1])
        axw.axhline(star, color=style.MUTED, ls='--', lw=1.0)
        axw.plot(b, gw.exact(b)['rho'][1], 'o', color=style.BRANCH[1], ms=8, mec='white', mew=1.2)
        axw.text(curve_b[-1], star + 0.006, r'Laplace limit $\rho^\ast$', ha='right', va='bottom',
                 fontsize=style.small(), color=style.INK_2)
        axw.set_xscale('log')
        axw.set_xlabel(r'inverse temperature $\beta$')
        axw.set_ylabel(r'upper-branch weight $\rho_\beta$')
        style.grid(axw)
        axw.set_title('branch weight (Thm.~4.3)')
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=125)
        plt.close(fig)
        frames.append(Image.open(buf).convert('P', palette=Image.ADAPTIVE, colors=256))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
    print('saved', out, f'{os.path.getsize(out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()

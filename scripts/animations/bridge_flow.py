"""Animation: the ideal diffusion bridge carries prior samples onto the branches.

Particles start from the prior N(0, I) on the 2-D latent of the exact two-branch toy
and follow the OU reference (λ = 1, g² = 2) conditioned on endpoints drawn from the
exact Gibbs target, i.e. the process at which the path-space bound is tight. The heat
map is the particle density; the dots are coloured by the branch they end on.
Writes docs/assets/bridge_flow.gif.

    python scripts/animations/bridge_flow.py
"""
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.toy.bratu_manifold import BratuManifold, Grid  # noqa: E402
from braid.viz import style  # noqa: E402

LO, HI = (-2.6, -2.6), (2.6, 2.6)


def bridge_paths(y, steps, rng):
    """OU (stationary N(0, I)) bridges from x0 ~ N(0, I) to fixed endpoints y; [steps+1, n, 2]."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = rng.standard_normal(y.shape)
    path = [x.copy()]
    for i in range(steps):
        a, b = np.exp(-(ts[i + 1] - ts[i])), np.exp(-(1.0 - ts[i + 1]))
        v1, v2 = 1 - a ** 2, max(1 - b ** 2, 1e-12)
        var = 1.0 / (1.0 / v1 + b ** 2 / v2)
        x = var * (a * x / v1 + b * y / v2) + np.sqrt(var) * rng.standard_normal(y.shape)
        path.append(x.copy())
    return ts, np.array(path)


def main(n=4000, n_dots=70, steps=40, beta=3.0, out='docs/assets/bridge_flow.gif'):
    from scipy.ndimage import gaussian_filter
    style.use('web', palette='ember')
    rng = np.random.default_rng(0)
    m = BratuManifold(lam=3.0)
    g = Grid(m, lo=LO, hi=HI, n=301)
    P = g.sample_exact(beta, n, generator=torch.Generator().manual_seed(0))
    lab = g.basin_of(P).numpy()
    ts, path = bridge_paths(P.numpy(), steps, rng)
    dots = rng.choice(n, n_dots, replace=False)
    colors = np.array([style.BRANCH[k] for k in lab[dots]])
    bins = [np.linspace(LO[0], HI[0], 160), np.linspace(LO[1], HI[1], 160)]
    frames = []
    for i in list(range(steps + 1)) + [steps] * 14:
        H, _, _ = np.histogram2d(path[i, :, 0], path[i, :, 1], bins=bins)
        H = gaussian_filter(H, 2.2)
        fig = plt.figure(figsize=(4.4, 4.2))
        ax = fig.add_subplot(111)
        ax.imshow(H ** 0.6, origin='lower', extent=(LO[1], HI[1], LO[0], HI[0]),
                  cmap=style.cmap('density'), aspect='auto', interpolation='bilinear')
        ax.scatter(path[i, dots, 1], path[i, dots, 0], s=10, c=colors, lw=0.4, edgecolors='white')
        style.bare(ax)
        ax.set_title(rf'bridge time $t = {ts[i]:.2f}$')
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=110)
        plt.close(fig)
        frames.append(Image.open(buf).convert('P', palette=Image.ADAPTIVE, colors=256))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
    print('saved', out, f'{os.path.getsize(out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()

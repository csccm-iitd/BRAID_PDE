"""Animation: two solutions drawing together as λ approaches the fold of the Bratu equation.

Left: the bifurcation diagram, with BRAID's two components moving along the exact curve.
Right: their fields with 90% bands at the current λ, against the exact solutions. The shaded
range lies beyond training. Writes docs/assets/bratu1d_fold.gif.

    python scripts/animations/bratu1d_fold.py [--run RUN] [--frames 80]
"""
import argparse
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures'))
from bratu1d_bifurcation import branch_stats, branch_thetas, bratu1d_exact, fold, load  # noqa: E402

from braid.viz import style  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='runs/final/bratu1d/b1d_s0')
    ap.add_argument('--frames', type=int, default=80)
    ap.add_argument('--out', default='docs/assets/bratu1d_fold.gif')
    a = ap.parse_args()
    style.use('web', palette='ember')
    problem, model, rec = load(a.run)
    T = rec['calibration'].get('T', 1.0)
    hi = problem.param_range[1]
    lam_c, _ = fold()
    x = problem.evaluation_points(200)
    th = np.linspace(0.05, 14, 600)
    lam_curve, umax_curve = th ** 2 / (2 * np.cosh(th / 4) ** 2), 2 * np.log(np.cosh(th / 4))
    half = a.frames // 2
    lams = 2.125 - 1.325 * np.cos(np.pi * np.arange(half) / (half - 1))
    stats = {round(float(q), 4): branch_stats(problem, model, float(q), x, n=64) for q in lams}
    images = []
    for lam in list(lams) + [lams[-1]] * 6 + list(lams[::-1]) + [lams[0]] * 6:
        s = stats[round(float(lam), 4)]
        fig = plt.figure(figsize=(9.2, 3.6))
        ax, axf = fig.subplots(1, 2, width_ratios=[1, 1.15])
        ax.plot(lam_curve, umax_curve, color=style.INK, lw=1.0, zorder=1)
        ax.axvspan(hi, lam_c, color=style.GRID, alpha=0.7, lw=0, zorder=0)
        ax.text(0.5 * (hi + lam_c), 3.9, 'beyond\ntraining', ha='center', va='top',
                fontsize=style.small(), color=style.INK_2)
        ax.axvline(lam, color=style.MUTED, lw=0.8, zorder=0)
        for k in range(2):
            ax.plot(lam, s[k][2].mean(), 'o', color=style.BRANCH[k], ms=9, mec='white', mew=1.2, zorder=4)
            axf.fill_between(x[:, 0], s[k][0] - style.Z90 * T * s[k][1], s[k][0] + style.Z90 * T * s[k][1],
                             color=style.BRANCH[k], alpha=0.25, lw=0)
            axf.plot(x[:, 0], s[k][0], color=style.BRANCH[k], label=('lower', 'upper')[k] + ' branch')
        if lam <= lam_c and branch_thetas(lam):
            for br in ('lower', 'upper'):
                axf.plot(x[:, 0], bratu1d_exact(float(lam), br, x.double())[:, 0], color=style.INK, lw=0.8, ls='--')
        ax.set_xlim(0.7, 3.6)
        ax.set_ylim(0, 4.0)
        ax.set_xlabel(r'$\lambda$')
        ax.set_ylabel(r'$\max_x u$')
        ax.set_title('Bifurcation diagram')
        axf.set_ylim(0, 4.0)
        axf.set_xlabel(r'$x$')
        axf.set_ylabel(r'$u(x)$')
        axf.set_title(rf'$\lambda = {lam:.2f}$')
        axf.legend(frameon=False, loc='upper right')
        style.grid(ax)
        style.grid(axf)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=105)
        plt.close(fig)
        images.append(Image.open(buf).convert('RGB'))
    pal = images[len(images) // 2].convert('P', palette=Image.ADAPTIVE, colors=128)
    frames = [im.quantize(palette=pal, dither=Image.NONE) for im in images]
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    print('saved', a.out, f'{os.path.getsize(a.out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()

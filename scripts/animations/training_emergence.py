"""Animation: the two Bratu 1D branches emerging during training.

Each frame is one training snapshot (log-spaced within each stage): max_x u against λ for both mixture
components, against the exact solution curve. Left: distinct seed amplitudes (the final recipe); right: the
same recipe with identical seed amplitudes, where both components settle on the lower branch. The bar below
shows the stage: decoder pretraining, branch seeding, joint training. Reads the snapshot files written by the
training-dynamics runs (runs/dynamics/<name>/snapshots.json, from scripts/training_dynamics.py). Writes docs/assets/training_emergence.gif.

    python scripts/animations/training_emergence.py [--distinct full_s0] [--identical sameseed_s0]
"""
import argparse
import io
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.viz import style  # noqa: E402

STAGES = (('pretrain', 'Decoder pretraining'), ('seed', 'Branch seeding'), ('joint', 'Joint training'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='runs/dynamics')
    ap.add_argument('--distinct', default='full_s0')
    ap.add_argument('--identical', default='sameseed_s0')
    ap.add_argument('--out', default='docs/assets/training_emergence.gif')
    a = ap.parse_args()
    style.use('web', palette='ember')
    runs = [json.load(open(f'{a.root}/{n}/snapshots.json')) for n in (a.distinct, a.identical)]
    lams = np.array(runs[0]['lams'])
    lo, hi = min(runs[0]['train']), max(runs[0]['train'])
    th = np.linspace(0.05, 14, 600)
    lam_curve, umax_curve = th ** 2 / (2 * np.cosh(th / 4) ** 2), 2 * np.log(np.cosh(th / 4))
    snaps = [r['snapshots'] for r in runs]
    n = min(len(s) for s in snaps)
    stage_of = [s['stage'] for s in snaps[0][:n]]
    pos = {}                                     # position of each frame on the stage bar, in [0, 3)
    for j, (st, _) in enumerate(STAGES):
        idx = [i for i in range(n) if stage_of[i] == st]
        for m, i in enumerate(idx):
            pos[i] = j + (m + 1) / len(idx)
    images = []
    for i in list(range(n)) + [n - 1] * 20:
        fig = plt.figure(figsize=(9.2, 3.5))
        for c, (title, S) in enumerate(zip(('Distinct seed amplitudes', 'Identical seed amplitudes'), snaps)):
            ax = fig.add_axes([0.07 + 0.5 * c, 0.33, 0.41, 0.58])      # explicit layout: plots, then the stage bar
            ax.axvspan(lo, hi, color=style.GRID, alpha=0.8, lw=0, zorder=0)
            ax.plot(lam_curve, umax_curve, color=style.INK, lw=1.0, zorder=1)
            u = np.array(S[i]['umax'])
            for k in range(u.shape[0]):
                ax.plot(lams, u[k], color=style.BRANCH[k], lw=2.0, zorder=3 + k, ls='-' if k == 0 else (0, (4, 2)),
                        label=f'Component {k + 1}')
            ax.set_xlim(lams[0], lams[-1]); ax.set_ylim(0, 6.2)
            ax.set_xlabel(r'$\lambda$'); ax.set_ylabel(r'$\max_x u$')
            ax.set_title(title)
            style.grid(ax)
            ax.text(0.5 * (lo + hi), 5.95, 'training range', ha='center', va='top', fontsize=style.small(),
                    color=style.INK_2)
            if c == 1:
                ax.plot([], [], color=style.INK, lw=1.0, label='Exact solutions')
                ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.9), fontsize=style.small())
        bar = fig.add_axes([0.07, 0.05, 0.91, 0.07])
        for j, (_, name) in enumerate(STAGES):
            cur = stage_of[i] == STAGES[j][0]
            bar.barh(0, 1, left=j, height=1, color=style.MUTED if cur else style.GRID, edgecolor='white', lw=2)
            bar.text(j + 0.5, 0, name, ha='center', va='center', fontsize=style.small(),
                     color='white' if cur else style.INK_2, fontweight='bold' if cur else 'normal')
        bar.plot([min(pos[i], 2.995)], [-0.8], marker='^', color=style.INK, ms=7, clip_on=False)
        bar.set_xlim(0, 3); bar.set_ylim(-0.5, 0.5); bar.axis('off')
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0.08)
        plt.close(fig)
        images.append(Image.open(buf).convert('RGB'))
    pal = images[-1].convert('P', palette=Image.ADAPTIVE, colors=96)
    frames = [im.quantize(palette=pal, dither=Image.NONE) for im in images]
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
    print('saved', a.out, f'{os.path.getsize(a.out) / 1e6:.1f} MB, {len(frames)} frames')


if __name__ == '__main__':
    main()

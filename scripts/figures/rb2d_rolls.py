"""Figure: Rayleigh–Bénard 2D, the three roll states from one model.

Rows: the three branches (1, 2 and 3 rolls in the box). Columns: the Dedalus reference (shifted and
mirrored onto the prediction: steady rolls are defined up to both, as in the scores), the
predicted posterior mean (same colour scale; lines are velocity streamlines), its absolute
error, and the posterior standard deviation (held-out temperature applied). Colour: the
temperature perturbation T'.

    python scripts/figures/rb2d_rolls.py [--web] [--run RUN] [--Ra 5000]
"""
import argparse
import os
import sys

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.evaluate.symmetry import align_periodic  # noqa: E402
from braid.viz import style  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402

TITLES = ('Reference', 'Predicted mean', 'Absolute error', 'Predictive s.d.')
# diverging map for T': ember blue (cool) -> white -> ember orange (warm)
TEMP = LinearSegmentedColormap.from_list('temp', ['#10305a', '#1d4e89', '#9fbfdf', '#ffffff',
                                                  '#f9c9a8', '#f26419', '#8a2f05'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    ap.add_argument('--run', default='runs/final/rb2d/rb2d_s0')
    ap.add_argument('--Ra', type=float, default=5000.0)
    a = ap.parse_args()
    style.use('web' if a.web else 'paper', palette='ember')
    problem, model, rec = load_run(a.run)
    Tcal = rec.get('calibration', {}).get('T', 1.0)
    nx, nz = 160, 41
    xs, zs = torch.arange(nx) * (problem.L / nx), torch.linspace(0.0, 1.0, nz)   # periodic in x
    gx, gz = torch.meshgrid(xs, zs, indexing='ij')
    x = torch.stack([gx.reshape(-1), gz.reshape(-1)], -1)
    with torch.no_grad():
        pred = model.predict(problem.to_eta(a.Ra)[0], x, n=32)
    refs = [(name, f(x)) for name, f in problem.references(a.Ra).items()
            if problem.target_branches is None or name in problem.target_branches]
    samples = [pred['u'][pred['branch'] == k] for k in range(model.K)]
    means = [s.mean(0) for s in samples]

    c = [0, 1, 3]                                   # u_x, u_z, T

    def aligned(u, r):                              # the image of r nearest to u, channels c
        y = align_periodic(u[:, c].flatten().numpy(), r[:, c].flatten().numpy(), (nx, nz, 3),
                           periodic=(0,), mirrors={0: (-1.0, 1.0, 1.0)}, pad=64)
        return torch.as_tensor(np.asarray(y)).reshape(-1, 3)

    def dist(u, r):   # relative L2 on u_x, u_z, T: matches each reference to its component
        return float((u[:, c] - aligned(u, r)).norm() / r[:, c].norm())

    def grid(f):
        return f.reshape(nx, nz).T.numpy()

    fig = style.figure('text', height=1.0 * len(refs) + 0.3)
    axes = fig.subplots(len(refs), 4, squeeze=False)
    vmax = max(float(r[:, 3].abs().max()) for _, r in refs)
    for i, (name, r) in enumerate(refs):
        k = min(range(model.K), key=lambda k: dist(means[k], r))
        mu, sd = means[k][:, c], samples[k][..., c].std(0)
        r = aligned(means[k], r)
        panels = ((r, 'field'), (mu, 'field'), ((mu - r).abs(), 'error'), (Tcal * sd, 'std'))
        for j, (f, role) in enumerate(panels):
            ax = axes[i, j]
            if role == 'field':
                im = ax.imshow(grid(f[:, 2]), origin='lower', extent=(0, problem.L, 0, 1), cmap=TEMP,
                               vmin=-vmax, vmax=vmax, aspect='auto', interpolation='bilinear')
                ax.streamplot(xs.numpy(), zs.numpy(), grid(f[:, 0]), grid(f[:, 1]), color=(1, 1, 1, 0.75),
                              density=0.6, linewidth=0.5, arrowsize=0.5)
            else:
                im = ax.imshow(grid(f[:, 2]), origin='lower', extent=(0, problem.L, 0, 1),
                               cmap=style.role_cmap(role), aspect='auto', interpolation='bilinear')
            style.bare(ax, square=False)
            ax.set_xlim(0, problem.L)
            ax.set_ylim(0, 1)
            style.colorbar(fig, im, ax)
            if i == 0:
                ax.set_title(TITLES[j])
        axes[i, 0].set_ylabel(name)
    style.save(fig, 'figures/rb2d_rolls' + ('_web' if a.web else ''))
    print('saved figures/rb2d_rolls; held-out T =', round(Tcal, 2))


if __name__ == '__main__':
    main()

"""Figure: Bratu 1D, both branches from one model at four values of λ.

Top: per branch, the posterior mean (line with markers), its 90% band (σ scaled by the
held-out temperature) and the exact solution (dashed); ρ is the posterior branch weight
at that λ. Bottom: the error of the posterior mean against the
band's half-width, so the uncertainty is visible at the scale of the error.

    python scripts/figures/bratu1d_branches.py [--web] [--run RUN]
"""
import argparse
import os
import sys

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.viz import style  # noqa: E402
from braid.viz.runs import branches_at, load_run  # noqa: E402

LAMBDAS = (1.5, 2.0, 2.5, 3.0)
MARKERS = {'lower': 'o', 'upper': 's'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    ap.add_argument('--run', default='runs/final/bratu1d/b1d_s0')
    ap.add_argument('--column', action='store_true', help='one-column version (AAAI 3.3 in), two λ')
    a = ap.parse_args()
    lambdas = (1.5, 3.0) if a.column else LAMBDAS
    style.use('web' if a.web else 'paper', palette='ember')
    problem, model, rec = load_run(a.run)
    T = rec['calibration'].get('T', 1.0)
    x = problem.evaluation_points(201)
    xs = x[:, 0].numpy()
    colour = {'lower': style.BRANCH[0], 'upper': style.BRANCH[1]}

    fig = style.figure('column', height=2.9) if a.column else style.figure('text', height=2.75)
    axes = fig.subplots(2, len(lambdas), sharex=True, height_ratios=[1.7, 1])
    for j, lam in enumerate(lambdas):
        ax, ex = axes[0, j], axes[1, j]
        refs = {n: f(x)[:, 0].numpy() for n, f in problem.references(lam).items()}
        bs = sorted(branches_at(problem, model, lam, x), key=lambda b: b.ref)
        for b in bs:
            c, half = colour[b.ref], style.Z90 * T * b.sd
            ax.fill_between(xs, b.mu - half, b.mu + half, color=c, alpha=0.25, lw=0)
            ax.plot(xs, b.mu, color=c, lw=1.1, marker=MARKERS[b.ref], ms=3.2, mfc='white', mec=c,
                    mew=0.8, markevery=(10, 20))
            ex.fill_between(xs, 0, 100 * half, color=c, alpha=0.25, lw=0)
            ex.plot(xs, 100 * abs(b.mu - refs[b.ref]), color=c, lw=0.9)
        for u in refs.values():
            ax.plot(xs, u, color=style.INK, lw=0.6, ls='--')
        rho = {b.ref: b.rho for b in bs}
        ax.text(0.97, 0.97, rf"$\rho = {rho.get('lower', 0):.2f} \,/\, {rho.get('upper', 0):.2f}$",
                transform=ax.transAxes, ha='right', va='top', fontsize=style.small(), color=style.INK_2)
        ax.set_ylim(-0.1, 4.5)
        ex.set_ylim(0, 2.6)
        for a_ in (ax, ex):
            style.few_ticks(a_, 3, 3)
            style.grid(a_)
            if j:
                a_.set_yticklabels([])
        ax.set_yticks([0, 1, 2, 3, 4])
        ex.set_xlabel(r'$x$')
        ax.set_title(rf'$\lambda = {lam:g}$')
    ex0 = axes[1, 0]
    ex0.set_ylabel(r'error $\times 10^{2}$')
    axes[0, 0].set_ylabel(r'$u(x)$')

    handles = [Line2D([], [], color=colour['lower'], marker='o', mfc='white', ms=3.2),
               Line2D([], [], color=colour['upper'], marker='s', mfc='white', ms=3.2),
               Patch(fc=style.MUTED, alpha=0.35, ec='none'),
               Line2D([], [], color=style.INK, lw=0.7, ls='--')]
    style.legend_below(fig, handles, ['lower branch', 'upper branch', r'90\% band (bottom: half-width)',
                                      'exact'], ncol=2 if a.column else None)
    style.save(fig, 'figures/bratu1d_branches' + ('_col' if a.column else '') + ('_web' if a.web else ''))
    print('saved figures/bratu1d_branches; held-out T =', round(T, 2))


if __name__ == '__main__':
    main()

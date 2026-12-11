"""Relative L2 of each mixture component's predicted mean against its nearest reference.

    python scripts/score_components.py RUN [RUN ...] [--param 5000]

RUN is a saved run (weights + record, with or without .json). Prints, per component, the
nearest known solution and the relative L2 error on the problem's evaluation channels.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from braid.train.trainer import component_mean  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--param', type=float, default=None, help='default: the nominal parameter')
    a = ap.parse_args()
    for run in a.runs:
        run = run[:-5] if run.endswith('.json') else run
        problem, model, rec = load_run(run)
        p = a.param if a.param is not None else problem.nominal_param()
        x = problem.evaluation_points()
        ch = list(problem.eval_channels) if problem.eval_channels else [0]
        refs = {k: f(x)[:, ch] for k, f in problem.references(p).items()}
        align = getattr(problem, 'align', None)       # symmetry-aligned error, as in evaluate()
        eta = problem.to_eta(p)[0]
        rho = model.branch.probs(eta[None])[0].tolist()
        parts = []
        for k in range(model.K):
            mu = component_mean(model, eta, k, x)[:, ch]
            err = {}
            for r, y in refs.items():
                if align is not None:
                    y = torch.as_tensor(align(mu.flatten().numpy(), y.flatten().numpy())).reshape(y.shape)
                err[r] = float((mu - y).norm() / y.norm())
            best = min(err, key=err.get)
            parts.append(f'{best} {err[best]:.3f} (ρ {rho[k]:.2f})')
        print(f'{os.path.basename(run):24s}', ' | '.join(parts), flush=True)


if __name__ == '__main__':
    main()

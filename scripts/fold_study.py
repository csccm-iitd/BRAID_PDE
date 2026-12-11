"""What a trained model does towards and past a fold, for Bratu 1D and 2D.

For each seed, λ and component: the predicted u_max and its spread, then a Newton refinement of
the predicted mean (the problem's refinement basis, from the mean). Past the fold no solution
exists, so the refinement cannot converge: its residual stays large. Saves a JSON of the cells
for scripts/figures/fold_behaviour.py.

    python scripts/fold_study.py bratu1d RUN [RUN ...] --out FILE.json
    python scripts/fold_study.py bratu2d RUN [RUN ...] --out FILE.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from braid.evaluate.refine import refine_mean  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402

GRIDS = {'bratu1d': [1.5, 2.0, 2.5, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.55, 3.6, 3.8],
         'bratu2d': [3.0, 4.0, 5.0, 6.0, 6.5, 6.6, 6.7, 6.75, 6.8, 6.85, 6.9, 7.0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem', choices=sorted(GRIDS))
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    cells = []
    for s, run in enumerate(a.runs):
        problem, model, _ = load_run(run)
        x = problem.evaluation_points()
        kind, n = problem.refine_basis
        for lam in GRIDS[a.problem]:
            with torch.no_grad():
                pred = model.predict(problem.to_eta(lam)[0], x, n=64)
            for k in range(model.K):
                u = pred['u'][pred['branch'] == k][..., 0].double()
                if len(u) < 2:
                    continue
                un, info = refine_mean(problem, u.mean(0), x.double(), lam, kind, n)
                peak = u.max(1).values
                cells.append(dict(seed=s, lam=lam, k=k, umax=float(peak.mean()), sd=float(peak.std()),
                                  refined_umax=float(un.max()), residual_before=info['residual_before'],
                                  residual_after=info['residual_after'], moved=info['moved'],
                                  iterations=info['iterations']))
                c = cells[-1]
                print(f"s{s} λ {lam:g} k{k}: umax {c['umax']:.3f}±{c['sd']:.4f} refined {c['refined_umax']:.3f} "
                      f"res {c['residual_before']:.1e}->{c['residual_after']:.1e} moved {c['moved']:.1e} "
                      f"it {c['iterations']}", flush=True)
    json.dump(cells, open(a.out, 'w'), indent=0)
    print('saved', a.out, np.round([len(cells)], 0))


if __name__ == '__main__':
    main()

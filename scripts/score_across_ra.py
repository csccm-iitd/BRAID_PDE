"""Rayleigh–Bénard: aligned rel. L2 of each component's mean against its nearest reference, Ra 4500–5500.
    python scripts/score_across_ra.py RUN [RUN ...]   (a per-seed table, then mean ± sd per cell)"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from braid.train.trainer import component_mean  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402

RAS = (4500.0, 4750.0, 5000.0, 5250.0, 5500.0)
table = {}
for run in sys.argv[1:]:
    p, m, _ = load_run(run)
    x, ch = p.evaluation_points(), list(p.eval_channels)
    for Ra in RAS:
        refs = {k: f(x)[:, ch] for k, f in p.references(Ra).items()}
        eta = p.to_eta(Ra)[0]
        best = {}
        for k in range(m.K):
            mu = component_mean(m, eta, k, x)[:, ch]
            err = {}
            for r, y in refs.items():
                ya = torch.as_tensor(p.align(mu.flatten().numpy(), y.flatten().numpy())).reshape(y.shape).to(mu)
                err[r] = float((mu - ya).norm() / ya.norm())
            r = min(err, key=err.get)
            best[r] = min(best.get(r, np.inf), err[r])
        for r in refs:
            table.setdefault((Ra, r), []).append(best.get(r, np.nan))
        print(run.split('/')[-1], f'Ra {Ra:.0f}', {r: round(v, 3) for r, v in best.items()}, flush=True)
names = sorted({r for _, r in table})
print('\nRa     ' + '  '.join(f'{n:>15s}' for n in names))
for Ra in RAS:
    print(f'{Ra:.0f}  ' + '  '.join(f'{np.nanmean(table[(Ra, n)]):.3f} ± {np.nanstd(table[(Ra, n)]):.3f}'
                                     for n in names))

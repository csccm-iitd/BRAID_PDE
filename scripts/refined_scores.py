"""NLL / CRPS / 90% coverage with a held-out temperature (fitted on the other parity half of
the parameter grid, as braid.evaluate.metrics.calibration), for two predictive distributions:
  braid    BRAID amortised component: mean and sd of its samples (current library numbers)
  refined  refined field u_n (the table's mean) with sd = |u_n − u_m|, the change when the
           refinement basis grows n → m = 1.5 n (a-posteriori error estimate), floored at
           1e-3 of its max. Gaussian NLL and closed-form Gaussian CRPS.
    python scripts/refined_scores.py RUN [RUN ...]"""
import math
import os
import sys

import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from braid.evaluate.metrics import coverage, crps_samples, gaussian_nll  # noqa: E402
from braid.evaluate.refine import refine_mean  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402


def crps_gauss(mu, sd, y):
    z = (y - mu) / sd
    return float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))))


def score(cells):
    out = {k: [] for k in ('nll', 'crps', 'cov90', 'T')}
    for i, c in cells:
        others = [o for j, o in cells if j % 2 != i % 2]
        T = max(1.0, float(np.sqrt(np.concatenate([((o['y'] - o['mu']) / o['sd']) ** 2 for o in others]).mean())))
        out['T'].append(T)
        out['nll'].append(gaussian_nll(c['mu'], c['sd'] * T, c['y']))
        out['cov90'].append(coverage(c['mu'], c['sd'] * T, c['y'], 0.9))
        out['crps'].append(crps_samples(c['samples'], c['y']) if 'samples' in c else crps_gauss(c['mu'], c['sd'] * T, c['y']))
    return {k: float(np.median(v) if k == 'T' else np.mean(v)) for k, v in out.items()}


def main(runs):
    tot = {'braid': [], 'refined': []}
    per_branch = {}                                   # (kind, branch) -> per-run scores
    for run in runs:
        problem, model, rec = load_run(run)
        torch.manual_seed(0)                              # fixed sampling: reproducible scores
        x = problem.evaluation_points()
        params = rec['config']['evaluate']['params']
        kind, n = problem.refine_basis
        cb, cr = [], []
        for i, p in enumerate(params):
            eta = problem.to_eta(p)[0]
            pred = model.predict(eta, x, n=64)
            refs = {k: f(x.double())[:, 0].numpy() for k, f in problem.references(p).items()
                    if problem.target_branches is None or k in problem.target_branches}
            for k in range(model.K):
                s = pred['u'][pred['branch'] == k][..., 0].double().numpy()
                if len(s) < 2:
                    continue
                mu = s.mean(0)
                name = min(refs, key=lambda b: np.linalg.norm(mu - refs[b]))
                y = refs[name]
                cb.append((i, dict(mu=mu, sd=np.maximum(s.std(0, ddof=1), 1e-12), y=y, samples=s, ref=name)))
                m_t = torch.as_tensor(mu)
                un = refine_mean(problem, m_t, x.double(), p, kind, n)[0].numpy()
                um = refine_mean(problem, torch.as_tensor(un), x.double(), p, kind, int(1.5 * n))[0].numpy()   # from u_n: stays on its branch near the fold
                d = np.abs(un - um)
                cr.append((i, dict(mu=un, sd=np.maximum(np.maximum(d, 1e-3 * d.max()), 1e-13 * np.abs(un).max()), y=y,
                                   l2=np.linalg.norm(un - y) / np.linalg.norm(y), ref=name)))
        sb, sr = score(cb), score(cr)
        tot['braid'].append(sb); tot['refined'].append(sr)
        for kind_, cells in (('braid', cb), ('refined', cr)):          # the same scores, one branch at a time
            for b in sorted({c['ref'] for _, c in cells}):
                sel = [(i, c) for i, c in cells if c['ref'] == b]
                if len({i % 2 for i, _ in sel}) == 2:              # held-out temperature needs both halves
                    per_branch.setdefault((kind_, b), []).append(score(sel))
        print(run.split('/')[-1], 'braid', {k: f'{v:.3g}' for k, v in sb.items()},
              '| refined', {k: f'{v:.3g}' for k, v in sr.items()},
              f"L2 {np.mean([c['l2'] for _, c in cr]):.2e}", flush=True)
    for k, v in tot.items():
        print(f'{k:8s}', {m: f"{np.mean([s[m] for s in v]):.3g} ± {np.std([s[m] for s in v]):.2g}" for m in v[0]})
    for (k, b), v in sorted(per_branch.items()):
        print(f'branch {b} {k:8s}', {m: f"{np.mean([s[m] for s in v]):.3g} ± {np.std([s[m] for s in v]):.2g}"
                                     for m in v[0]})


if __name__ == '__main__':
    torch.set_grad_enabled(True)
    main(sys.argv[1:])

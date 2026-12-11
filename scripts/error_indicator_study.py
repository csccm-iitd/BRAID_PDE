"""Bratu 1D: how well does each indicator rank the error of BRAID's branch means?

Per (seed, λ, branch k), at the trained mean weights w: the Gauss–Newton (Laplace) linearisation
of the residual at m collocation points, MacKay evidence α, β, and the Newton correction
d = −(βJᵀJ + αI)⁻¹ βJᵀr, a damped step toward the PDE root. Indicators: |G d| (the correction
in field space), the Laplace σ, sqrt(σ² + |Gd|²), the residual norm, BRAID's own sample spread,
and the spread over seeds (a deep ensemble). Only distinct branches are scored (a component
that lands on a branch another component covers is "lost" and reported separately); λ outside
the training range [1.5, 3] is scored separately. Also: risk–coverage, and a conformal 90%
interval for u(1/2) calibrated on held-out λ. Saves the per-cell table for
scripts/figures/error_indicator.py.

    python scripts/error_indicator_study.py RUN [RUN ...] [--points 400] [--out FILE.npy]

--points 0 (default) uses the training collocation points (64 for Bratu 1D); a positive value
uses that many uniform interior points instead (a finer a-posteriori check).
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from braid.viz.runs import load_run  # noqa: E402

TRAIN = np.linspace(1.5, 3.0, 13)
EXTRA = np.array([1.2, 1.3, 1.4, 3.1, 3.2, 3.3])
CAL = {1.75, 2.25, 2.75}          # calibration λ for the conformal step
N_DRAWS = 256                     # latent draws averaged into the mean weights


def evidence(H, r, w):
    lam_h = torch.linalg.eigvalsh(H).clamp_min(0)
    rows = len(r)
    alpha, beta = 1.0 / float((w ** 2).mean()), (rows - 1) / float((r ** 2).sum())
    for _ in range(500):
        ge = float((beta * lam_h / (beta * lam_h + alpha)).sum())
        a1, b1 = ge / float((w ** 2).sum()), max(rows - ge, 1.0) / float((r ** 2).sum())
        done = abs(a1 / alpha - 1) < 1e-9 and abs(b1 / beta - 1) < 1e-9
        alpha, beta = a1, b1
        if done:
            break
    return alpha, beta, ge


def cell(problem, model, lam, k, cb, points):
    eta = problem.to_eta(torch.tensor([lam]))
    with torch.no_grad():
        b1 = model.onehot(k, model.K, N_DRAWS, eta)       # weights() samples the latent v:
        w = model.weights(eta.expand(N_DRAWS, -1), b1, sample_h=False)[0].mean(0)   # average
    xi, xb = problem.collocation()
    if points:                               # a finer grid than training (a posteriori check)
        xi = torch.linspace(0.0, 1.0, points + 2)[1:-1, None]
    xe, xq = problem.evaluation_points(), torch.tensor([[0.5]])
    param = torch.tensor([lam])
    m = len(xi)

    def rvec(v):
        xx = xi[None].clone().requires_grad_(True)
        R = problem.residual(model.decoder(xx, v[None]), xx, param)[0] / m ** 0.5
        return torch.cat([R, model.decoder(xb[None], v[None])[0, :, 0] * cb])

    def field(v, x):
        return model.decoder(x[None], v[None])[0, :, 0]

    J = torch.autograd.functional.jacobian(rvec, w)
    r = rvec(w).detach()
    G = torch.autograd.functional.jacobian(lambda v: field(v, xe), w)
    g = torch.autograd.functional.jacobian(lambda v: field(v, xq), w)[0]
    H = J.T @ J
    alpha, beta, ge = evidence(H, r, w)
    S = torch.linalg.inv(beta * H + alpha * torch.eye(len(w)))
    S = 0.5 * (S + S.T)
    d = -(S @ (beta * J.T @ r))
    sd = torch.sqrt(((G @ S) * G).sum(-1).clamp_min(0)).detach().numpy()
    bias = (G @ d).detach().numpy()
    mu = field(w, xe).detach().numpy()
    muq, sq, bq = float(field(w, xq)), float(torch.sqrt(g @ S @ g)), float(g @ d)
    refs = problem.references(lam)
    ys = {b: f(xe)[:, 0].numpy() for b, f in refs.items()}
    name = min(ys, key=lambda b: np.linalg.norm(mu - ys[b]))
    y, yq = ys[name], float(refs[name](xq)[0, 0])
    with torch.no_grad():
        pred = model.predict(eta[0], xe, n=64)
        us = pred['u'][pred['branch'] == k][..., 0].numpy()
    own = us.std(0) if len(us) > 1 else np.full_like(mu, np.nan)
    ny = np.linalg.norm(y)
    rel = lambda a: float(np.sqrt((a ** 2).sum()) / ny)          # noqa: E731
    return dict(lam=lam, k=k, ref=name, mu=mu, y=y, err=rel(mu - y), sd=rel(sd), bias=rel(bias),
                rmse=rel(np.sqrt(sd ** 2 + bias ** 2)), own=rel(own), res=float(r.norm()),
                eq=muq - yq, sq=sq, bq=bq, err_ref=rel(mu + bias - y), m=m,
                err_step=rel(field(w + d, xe).detach().numpy() - y),
                rho=float(model.branch.probs(eta)[0, k]))


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok])[0] if ok.sum() > 3 else np.nan


def main(runs, points, out):
    cells = []
    for s, run in enumerate(runs):
        problem, model, rec = load_run(run)
        torch.set_default_dtype(torch.float64)
        model.double()
        ob = rec['config']['objective']
        cb = (ob['gamma'] / ob['beta']) ** 0.5           # energy ∝ β mean R² + 2γ mean B² (2 endpoints)
        for lam in np.concatenate([TRAIN, EXTRA]):
            here = [cell(problem, model, float(lam), k, cb, points) for k in range(model.K)]
            here = [c for c in here if c['rho'] > 0.05]
            for c in here:                    # a duplicate of a branch another component covers
                twins = [o for o in here if o['ref'] == c['ref'] and o is not c]
                c['lost'] = bool(twins) and c['err'] > min(o['err'] for o in twins)
                c['seed'], c['train'] = s, bool(TRAIN[0] - 1e-9 <= lam <= TRAIN[-1] + 1e-9)
                cells.append(c)
    # deep ensemble over seeds: sd of the seeds' means of the same (λ, branch)
    for c in cells:
        mates = [o['mu'] for o in cells if o['lam'] == c['lam'] and o['ref'] == c['ref'] and not o['lost']]
        c['ens'] = float(np.sqrt(np.var(mates, 0).sum()) / np.linalg.norm(c['y'])) if len(mates) > 1 else np.nan
    lost = [c for c in cells if c['lost']]
    keep = [c for c in cells if not c['lost']]
    tr = [c for c in keep if c['train']]
    print(f'{len(cells)} cells, {len(lost)} lost-branch duplicates (seeds {sorted({c["seed"] for c in lost})}), '
          f'{len(tr)} distinct in-range, {len(keep) - len(tr)} extrapolated; m = {cells[0]["m"]} training points')
    keys = (('rmse', 'predicted RMSE sqrt(σ²+(Gd)²)'), ('bias', 'Newton correction |Gd| alone'),
            ('sd', 'Laplace σ alone'), ('own', 'BRAID own sd'),
            ('ens', '5-seed ensemble sd'), ('res', 'residual norm'))
    print('\nSpearman(err, predictor), in-range distinct cells:')
    print(f"{'predictor':34s} pooled  lower  upper  per-seed within-branch [min, max]")
    for key, label in keys:
        per = [sp([c[key] for c in tr if c['seed'] == s and c['ref'] == b], [c['err'] for c in tr if c['seed'] == s and c['ref'] == b])
               for s in range(len(runs)) for b in ('lower', 'upper')]
        row = [sp([c[key] for c in tr if b is None or c['ref'] == b], [c['err'] for c in tr if b is None or c['ref'] == b])
               for b in (None, 'lower', 'upper')]
        print(f"{label:34s} {row[0]:+.2f}  {row[1]:+.2f}  {row[2]:+.2f}  [{np.nanmin(per):+.2f}, {np.nanmax(per):+.2f}]")
    for name, group in (('in-range', tr), ('extrapolated', [c for c in keep if not c['train']])):
        ratio = np.array([c['rmse'] / c['err'] for c in group])
        print(f"{name}: median err {np.median([c['err'] for c in group]):.2e}, predicted/err median {np.median(ratio):.2f} "
              f"[10%: {np.percentile(ratio, 10):.2f}, 90%: {np.percentile(ratio, 90):.2f}], one-step err/err median "
              f"{np.median([c['err_ref'] / c['err'] for c in group]):.3f} (nonlinear decoder(w+d): "
              f"{np.median([c['err_step'] / c['err'] for c in group]):.3f})")
    ins, out = np.median([c['rmse'] for c in tr]), np.median([c['rmse'] for c in keep if not c['train']])
    print(f'predicted RMSE median: in-range {ins:.2e}, extrapolated {out:.2e} (should rise)')
    if lost:
        print(f"lost-branch cells: predicted RMSE median {np.median([c['rmse'] for c in lost]):.2e}, "
              f"err {np.median([c['err'] for c in lost]):.2e} (vs distinct {np.median([c['err'] for c in keep]):.2e})")
    # risk–coverage: keep the q fraction with the smallest prediction; mean error of the kept set
    print('\nrisk–coverage (in-range): mean err of the kept fraction q')
    err = np.array([c['err'] for c in tr])
    print('q      ' + '  '.join(f'{q:5.2f}' for q in (0.25, 0.5, 0.75, 1.0)) + '   AURC')
    for key, label in (('oracle', 'oracle'),) + keys:
        v = err if key == 'oracle' else np.array([c[key] for c in tr])
        order = np.argsort(np.where(np.isfinite(v), v, np.inf))
        curve = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
        qs = [curve[max(int(q * len(err)) - 1, 0)] for q in (0.25, 0.5, 0.75, 1.0)]
        print(f"{label[:6]:6s} " + '  '.join(f'{x:.1e}' for x in qs) + f'  {curve.mean():.2e}')
    # conformal QoI interval on held-out λ: scale τ from calibration λ, coverage on the others
    print('\nconformal 90% QoI interval for u(1/2) (calibration λ ' + ', '.join(f'{v:g}' for v in sorted(CAL)) + '):')
    for label, score in (('BRAID mean, RMSE', lambda c: abs(c['eq']) / np.hypot(c['sq'], c['bq'])),
                         ('one-step mean, σ', lambda c: abs(c['eq'] + c['bq']) / c['sq']),
                         ('BRAID mean, σ', lambda c: abs(c['eq']) / c['sq'])):
        cal = np.array([score(c) for c in tr if round(c['lam'], 4) in {round(v, 4) for v in CAL}])
        tau = np.quantile(cal, min(1.0, 0.9 * (1 + 1 / len(cal))))
        for name, group in (('in-range test', [c for c in tr if round(c['lam'], 4) not in {round(v, 4) for v in CAL}]),
                            ('extrapolated', [c for c in keep if not c['train']])):
            z = np.array([score(c) for c in group])
            print(f'  {label:17s} τ = {tau:8.3g}: {name} coverage {np.mean(z <= tau):.2f} '
                  f'(uncalibrated 1.645: {np.mean(z <= 1.645):.2f})')
    if out:
        np.save(out, [{k: v for k, v in c.items() if k not in ('mu', 'y')} for c in cells], allow_pickle=True)
        print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--points', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    torch.set_grad_enabled(True)
    torch.manual_seed(0)                       # BRAID's own spread is a sample estimate
    main(a.runs, a.points, a.out)

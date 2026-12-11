"""Scores for multi-branch posteriors, against all known reference solutions.

Conventions (identical for every method):
  - each posterior component (branch k) is summarised by its sample mean and std;
  - a component is assigned to its nearest reference by relative L2;
  - a reference counts as recovered when some component attains relative L2
    below `tau` (0.9, the paper's rule; a strict 0.1 is reported too);
  - missed references score 1.0 in the all-branch L2 (the error of predicting zero);
  - duplicates: component means within relative distance `merge_tol` are merged,
    giving the effective number of branches K_eff;
  - coverage of central intervals is reported raw (no rescaling) and with one
    temperature T = max(1, rms z-score) fitted on held-out parameter values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def coverage(mu, sd, y, level: float) -> float:
    z = norm.ppf(0.5 + level / 2)
    return float(np.mean(np.abs(y - mu) <= z * sd))


def gaussian_nll(mu, sd, y) -> float:
    return float(np.mean(0.5 * np.log(2 * math.pi * sd ** 2) + 0.5 * ((y - mu) / sd) ** 2))


def crps_samples(samples: np.ndarray, y: np.ndarray) -> float:
    """Empirical CRPS, averaged over points: E|X - y| - ½ E|X - X'|."""
    a = np.abs(samples - y[None]).mean(0)
    b = np.abs(samples[:, None] - samples[None]).mean((0, 1))
    return float(np.mean(a - 0.5 * b))


def k_eff(means: np.ndarray, merge_tol: float = 0.1) -> int:
    """Number of distinct components after merging means within relative distance merge_tol."""
    K = len(means)
    parent = list(range(K))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(K):
        for j in range(i + 1, K):
            scale = max(np.linalg.norm(means[i]), np.linalg.norm(means[j]), 1e-12)
            if np.linalg.norm(means[i] - means[j]) / scale < merge_tol:
                parent[find(i)] = find(j)
    return len({find(i) for i in range(K)})


@dataclass
class ParamReport:
    param: float
    rho: list
    assignment: list                 # reference name per component
    l2: dict                         # reference -> best relative L2 (inf if missed)
    recovered: dict                  # reference -> bool (tau)
    strict: dict                     # reference -> bool (0.1)
    all_branch_l2: float
    k_eff: int
    cells: list = field(default_factory=list)    # per recovered reference: mu, sd, y, samples


def score_param(param: float, samples: dict, refs: dict, rho, tau: float = 0.9,
                merge_tol: float = 0.1, align=None) -> ParamReport:
    """samples: k -> [n, N] samples of component k; refs: name -> [N].

    align(mu, y) -> y': for problems whose solutions are defined up to a symmetry (e.g. a
    translation of a periodic pattern), the image of reference y nearest to the mean mu.
    Errors and calibration are then measured against that image."""
    means = {k: s.mean(0) for k, s in samples.items()}
    names = list(refs)
    images = {k: {r: (refs[r] if align is None else align(means[k], refs[r])) for r in names}
              for k in samples}
    dist = {k: {r: rel_l2(means[k], images[k][r]) for r in names} for k in samples}
    assign = {k: min(dist[k], key=dist[k].get) for k in samples}
    best, owner = {r: math.inf for r in names}, {}
    for k, r in assign.items():
        if dist[k][r] < best[r]:
            best[r], owner[r] = dist[k][r], k
    cells = []
    for r, k in owner.items():
        if best[r] >= tau:           # calibration is scored on recovered branches only
            continue
        s = samples[k]
        cells.append(dict(ref=r, k=k, mu=s.mean(0), sd=np.maximum(s.std(0, ddof=1), 1e-8),
                          y=images[k][r], samples=s, l2=best[r]))
    return ParamReport(
        param=float(param), rho=[float(x) for x in rho], assignment=[assign[k] for k in sorted(samples)],
        l2=best, recovered={r: best[r] < tau for r in names}, strict={r: best[r] < 0.1 for r in names},
        all_branch_l2=float(np.mean([best[r] if best[r] < tau else 1.0 for r in names])),
        k_eff=k_eff(np.stack([means[k] for k in sorted(samples)]), merge_tol), cells=cells)


def calibration(reports: list, levels=(0.5, 0.8, 0.9, 0.95)) -> dict:
    """Raw and held-out-temperature coverage, NLL and CRPS over all recovered cells.

    The held-out temperature for a cell at parameter index i is fitted on the cells
    of the other parity half of the parameter grid (never on the cell itself)."""
    cells = [(i, c) for i, rep in enumerate(reports) for c in rep.cells]
    out = {f'raw{int(l * 100)}': [] for l in levels}
    out.update({f'heldout{int(l * 100)}': [] for l in levels})
    out.update(nll_raw=[], nll_heldout=[], crps=[], T=[])
    for i, c in cells:
        others = ([o for j, o in cells if j % 2 != i % 2]
                  or [o for _, o in cells if o is not c])
        if others:
            z2 = np.concatenate([((o['y'] - o['mu']) / o['sd']) ** 2 for o in others])
            T = max(1.0, float(np.sqrt(z2.mean())))
        else:
            T = 1.0                  # a single cell: no held-out data to fit a temperature
        out['T'].append(T)
        for l in levels:
            out[f'raw{int(l * 100)}'].append(coverage(c['mu'], c['sd'], c['y'], l))
            out[f'heldout{int(l * 100)}'].append(coverage(c['mu'], c['sd'] * T, c['y'], l))
        out['nll_raw'].append(gaussian_nll(c['mu'], c['sd'], c['y']))
        out['nll_heldout'].append(gaussian_nll(c['mu'], c['sd'] * T, c['y']))
        out['crps'].append(crps_samples(c['samples'], c['y']))
    return {k: float(np.mean(v)) if k != 'T' else float(np.median(v)) for k, v in out.items() if v}

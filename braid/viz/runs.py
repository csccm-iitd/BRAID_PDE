"""Load a saved run and summarise its branches at one parameter value, for figures."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch

from ..evaluate.refine import refine_mean
from ..train.trainer import build, dtype_of


def load_run(run: str):
    """(problem, model, record) for a run saved as <run>.pt and <run>.json."""
    rec = json.load(open(run + '.json'))
    torch.set_default_dtype(dtype_of(rec['config']))
    problem, model = build(rec['config'])
    model.load_state_dict(torch.load(run + '.pt', map_location='cpu'))
    model.eval()
    return problem, model, rec


@dataclass
class Branch:
    k: int                      # mixture component
    rho: float                  # posterior branch weight at this parameter
    mu: np.ndarray              # posterior mean [N] (first channel)
    sd: np.ndarray              # posterior standard deviation [N]
    ref: str | None = None      # nearest reference branch, if any
    refined: np.ndarray | None = None


@torch.no_grad()
def _predict(problem, model, param, x, n):
    eta = problem.to_eta(param)
    rho = model.branch.probs(eta)[0].numpy()
    pred = model.predict(eta[0], x, n=n)
    return rho, pred


def branches_at(problem, model, param: float, x: torch.Tensor, n: int = 128,
                refine: bool = False) -> list[Branch]:
    """Every component with samples at `param`, matched to its nearest reference branch."""
    rho, pred = _predict(problem, model, param, x, n)
    refs = {name: f(x)[:, 0].numpy() for name, f in problem.references(param).items()}
    out = []
    for k in range(model.K):
        u = pred['u'][pred['branch'] == k][..., 0].numpy()
        if len(u) == 0:
            continue
        b = Branch(k=k, rho=float(rho[k]), mu=u.mean(0), sd=u.std(0))
        if refs:
            b.ref = min(refs, key=lambda r: np.linalg.norm(b.mu - refs[r]) / np.linalg.norm(refs[r]))
        if refine:
            field, _ = refine_mean(problem, torch.as_tensor(b.mu), x, param)
            b.refined = field.numpy()
        out.append(b)
    return out

"""Run the three stages from a config dict and score the result.

    from braid.train.trainer import run
    record = run(config)          # config: see configs/*.yaml

The record holds the config, timings, training history and the evaluation
(per-parameter branch reports and calibration), and is written as JSON together
with the model weights when `out_dir` is given.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import time

import numpy as np
import torch

from ..evaluate.metrics import calibration, score_param
from ..model.braid import BRAID, seed_everything
from ..model.decoder import ConstrainedDecoder
from ..physics import registry
from . import stages


def build(config: dict):
    problem = registry.make(config['problem'])
    m = dict(config['model'])
    constrained = getattr(problem, 'hard_constraints', False)
    model = BRAID(eta_dim=1, n_branches=m.pop('branches', problem.n_branches),
                  space_dim=problem.encoded_dim if constrained else problem.space_dim,
                  field_dim=problem.raw_dim if constrained else problem.field_dim, **m)
    if constrained:                  # exact constraints: see ConstrainedDecoder
        model.decoder = ConstrainedDecoder(model.decoder, problem.encode, problem.assemble)
    return problem, model


@torch.no_grad()
def component_mean(model: BRAID, eta, k: int, x, n: int = 32):
    """Posterior mean of mixture component k at points x [M, d] -> [M, field_dim]."""
    b = model.onehot(torch.full((n,), k, device=eta.device), model.K, n, eta.reshape(1, -1))
    u, _, _ = model.fields(eta.reshape(1, -1).expand(n, -1), b, x)
    return u.mean(0)


@torch.no_grad()
def evaluate(model: BRAID, problem, params, n_samples: int = 64, n_points: int | None = None,
             tau: float = 0.9, refine: bool = False):
    """Per-parameter branch reports. With refine=True each recovered branch's mean is also
    refined against the PDE residual (refine.py) and its error stored as `l2_refined`."""
    x = problem.evaluation_points() if n_points is None else problem.evaluation_points(n_points)
    reports = []
    for p in params:
        pred = model.predict(problem.to_eta(p)[0], x, n=n_samples)
        ch = list(problem.eval_channels) if problem.eval_channels else slice(None)
        u = pred['u'][..., ch].flatten(1).cpu().numpy()                 # [n, N * channels]
        br = pred['branch'].cpu().numpy()
        samples = {k: u[br == k] for k in range(model.K)}
        targets = problem.target_branches
        refs = {name: f(x)[..., ch].flatten().cpu().numpy()
                for name, f in problem.references(p).items() if targets is None or name in targets}
        rep = score_param(p, samples, refs, pred['rho'].cpu().numpy(), tau,
                          align=getattr(problem, 'align', None))
        if refine:
            rep.l2_refined, rep.refine_info = {}, {}
            eta = problem.to_eta(p)[0]
            x64 = x.cpu().double()                    # refined errors reach 1e-11: score in float64
            refs64 = {name: f(x64)[..., ch].flatten().numpy() for name, f in problem.references(p).items()}
            for cell in rep.cells:
                def mean_at(pts, k=cell['k'], eta=eta):
                    return component_mean(model, eta, k, pts.to(x)).cpu().double()
                with torch.enable_grad():
                    u_ref, info = problem.refine_field(mean_at, p, x64)
                aligned = getattr(problem, 'align', None) is not None   # shifted reference: keep it
                y = cell['y'] if aligned else refs64[cell['ref']]
                u_ref = u_ref.reshape(-1).double().numpy()
                rep.l2_refined[cell['ref']] = float(np.linalg.norm(u_ref - y) / np.linalg.norm(y))
                rep.refine_info[cell['ref']] = info
        reports.append(rep)
    return reports


def _git_commit() -> str:
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=os.path.dirname(__file__), stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return 'uncommitted'


def dtype_of(config: dict) -> torch.dtype:
    """The run's floating-point type, `dtype: float64` in the config (default float32). Large
    spectral bases need float64: their weights cancel, and in float32 a solver can lower the
    rounding error of the residual instead of the residual itself."""
    return {'float32': torch.float32, 'float64': torch.float64}[config.get('dtype', 'float32')]


def run(config: dict, out_dir: str | None = None) -> dict:
    config = copy.deepcopy(config)
    tag = config.get('tag', config['problem']['name'])
    seed_everything(config.get('seed', 0))
    torch.set_default_dtype(dtype_of(config))
    device = config.get('device', 'cpu')
    if device.startswith('cuda') and not torch.cuda.is_available():
        device = 'cpu'
    torch.set_default_device(device)
    problem, model = build(config)
    st = config.get('stages', {})
    t0 = time.perf_counter()
    if config.get('resume_seeded'):  # restart after seeding from its saved weights
        model.load_state_dict(torch.load(config['resume_seeded'], map_location=device))
    else:
        stages.pretrain_decoder(model, problem, tag=tag, **st.get('pretrain_decoder', {}))
        stages.seed_distinct(model, problem, tag=tag, **st.get('seed_branches', {}))
    if out_dir and not config.get('resume_seeded'):   # seeding can be expensive: keep it
        os.makedirs(out_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(out_dir, f'{tag}_seeded.pt'))
    seed_everything(config.get('seed', 0) + 2)      # joint training draws the same either way
    gen = torch.Generator(device=device).manual_seed(config.get('seed', 0) + 1)
    history = stages.train_joint(model, problem, tag=tag, generator=gen,
                                 **config.get('objective', {}), **st.get('train_joint', {}))
    if 'finetune_lbfgs' in st:
        obj = {k: v for k, v in config.get('objective', {}).items() if k in ('beta', 'gamma', 'hypernet_l2')}
        history += stages.finetune_lbfgs(model, problem, tag=tag, **obj, **st['finetune_lbfgs'])
    train_s = time.perf_counter() - t0
    if out_dir:                      # keep the trained model even if evaluation fails
        os.makedirs(out_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(out_dir, f'{tag}.pt'))
    ev = config.get('evaluate', {})
    reports = evaluate(model, problem, ev.get('params', []), ev.get('samples', 64),
                       refine=ev.get('refine', False))
    record = dict(config=config, commit=_git_commit(), train_seconds=train_s, history=history,
                  calibration=calibration(reports),
                  reports=[{k: v for k, v in vars(r).items() if k != 'cells'} for r in reports])
    for r in record['reports']:
        r['l2'] = {k: (None if not np.isfinite(v) else v) for k, v in r['l2'].items()}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f'{tag}.json'), 'w') as f:
            json.dump(record, f, indent=1)
    torch.set_default_device('cpu')
    return record

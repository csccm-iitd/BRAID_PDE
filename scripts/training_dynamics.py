"""Bratu 1D training dynamics: retrain the final recipe (config from runs/final/bratu1d/b1d_s<seed>.json) and
snapshot every component during all three stages (decoder pretraining, branch seeding, joint training).
Snapshots do not change training: the evaluation uses mean weights (deterministic) and runs inside
torch.random.fork_rng, so the random stream of training is untouched. Run from the repo root:
    python scripts/training_dynamics.py --seed 0 [--device cuda:0]                 # distinct seeds
    python scripts/training_dynamics.py --seed 0 [--device cuda:0] --same-seeds    # identical seeds
Writes runs/dynamics/<name>/snapshots.json and the trained model; scripts/animations/training_emergence.py
animates them.

Per snapshot (stage, step within stage, global step):
  umax[k][i]   max_x of component k's mean field at LAMS[i] (bifurcation diagram over training)
  l2[k][j]     relative L2 of component k against its nearest exact branch at the training λ
  near[k][j]   that branch's name
  sd[k]        raw posterior spread of component k at λ = 2.25 (rms over x of the sample std, 16 samples)
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from braid.train import stages, trainer  # noqa: E402

LAMS = [round(v, 4) for v in np.linspace(0.6, 3.6, 31)]
TRAIN = [1.5, 2.0, 2.5, 3.0]
ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--device', default='cpu')
ap.add_argument('--same-seeds', action='store_true', help='counterfactual: identical seed amplitudes [1, 1]')
ap.add_argument('--per-stage', type=int, default=40, help='snapshots per stage (log-spaced)')
a = ap.parse_args()

cfg = copy.deepcopy(json.load(open(f'runs/final/bratu1d/b1d_s{a.seed}.json'))['config'])
cfg['device'] = a.device
name = f"{'sameseed' if a.same_seeds else 'full'}_s{a.seed}"
if a.same_seeds:
    cfg['problem']['seed_amplitudes'] = [1.0, 1.0]
cfg['tag'] = name
OUT = f'runs/dynamics/{name}'
os.makedirs(OUT, exist_ok=True)

STEPS = {'pretrain': cfg['stages']['pretrain_decoder']['steps'], 'seed': cfg['stages']['seed_branches']['steps'],
         'joint': cfg['stages']['train_joint']['steps']}
WHEN = {s: sorted({0, n} | {int(round(v)) for v in np.geomspace(1, n, a.per_stage)}) for s, n in STEPS.items()}
state = {'stage': None, 'i': 0, 'global': 0, 'model': None, 'problem': None}
snaps = []


@torch.no_grad()
def snapshot():
    model, problem = state['model'], state['problem']
    x = problem.evaluation_points(200).to(torch.get_default_dtype())
    dev = x.device
    with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
        was = model.training
        model.eval()
        umax, l2, near, sd = [], [], [], []
        for k in range(model.K):
            umax.append([float(stages.component_field(model, problem.to_eta(l)[0], k, x)[:, 0].max()) for l in LAMS])
            row, nm = [], []
            for lam in TRAIN:
                u = stages.component_field(model, problem.to_eta(lam)[0], k, x)[:, 0].double().cpu().numpy()
                refs = {b: f(x.double().cpu())[:, 0].numpy() for b, f in problem.references(lam).items()}
                d = {b: float(np.linalg.norm(u - r) / np.linalg.norm(r)) for b, r in refs.items()}
                b = min(d, key=d.get)
                row.append(d[b]); nm.append(b)
            l2.append(row); near.append(nm)
        pred = model.predict(problem.to_eta(2.25)[0], x, n=16)
        for k in range(model.K):
            s = pred['u'][pred['branch'] == k][..., 0]
            sd.append(float(s.std(0).pow(2).mean().sqrt()) if len(s) > 1 else None)
        rho = model.branch.probs(problem.to_eta(2.25))[0].tolist()
        model.train(was)
    snaps.append(dict(stage=state['stage'], step=state['i'], global_step=state['global'], umax=umax, l2=l2,
                      near=near, sd=sd, rho=rho, t=time.time() - T0))


def stage_wrapper(fn, label):
    def wrapped(model, problem, *args, **kw):
        state.update(stage=label, i=0, model=model, problem=problem)
        snapshot()
        out = fn(model, problem, *args, **kw)
        state['i'] = STEPS[label]
        if not snaps or snaps[-1]['stage'] != label or snaps[-1]['step'] != state['i']:
            snapshot()
        return out
    return wrapped


_step = torch.optim.Adam.step


def counted_step(self, *args, **kw):
    out = _step(self, *args, **kw)
    if state['stage'] is not None:
        state['i'] += 1
        state['global'] += 1
        if state['i'] in WHEN[state['stage']] and state['i'] < STEPS[state['stage']]:
            snapshot()
    return out


torch.optim.Adam.step = counted_step
stages.pretrain_decoder = stage_wrapper(stages.pretrain_decoder, 'pretrain')
stages.seed_branches = stage_wrapper(stages.seed_branches, 'seed')
stages.train_joint = stage_wrapper(stages.train_joint, 'joint')
T0 = time.time()
rec = trainer.run(cfg, OUT)
json.dump(dict(name=name, seed=a.seed, lams=LAMS, train=TRAIN, steps=STEPS, snapshots=snaps,
               final_reports=rec['reports'], train_seconds=rec['train_seconds']),
          open(f'{OUT}/snapshots.json', 'w'))
print('wrote', f'{OUT}/snapshots.json', len(snaps), 'snapshots', f"{rec['train_seconds'] / 60:.0f} min")

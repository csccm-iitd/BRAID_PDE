"""Continue a trained run with the L-BFGS stage (finetune_lbfgs) and evaluate it.

    python scripts/finetune_checkpoint.py RUN_DIR/TAG.json [key=value ...] --out DIR

The run's config is rebuilt, its checkpoint loaded (or the one given by --weights, e.g. the
TAG_seeded.pt saved after seeding), and `stages.finetune_lbfgs` (if configured, with the
overrides given, e.g. stages.finetune_lbfgs.steps=600) applied before the usual evaluation.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from braid.cli import apply_override
from braid.train import stages
from braid.train.trainer import build, calibration, evaluate

ap = argparse.ArgumentParser()
ap.add_argument('record')
ap.add_argument('overrides', nargs='*')
ap.add_argument('--out', required=True)
ap.add_argument('--weights', default=None)
args = ap.parse_args()
config = json.load(open(args.record))['config']
for item in args.overrides:
    apply_override(config, item)
tag = config['tag']
torch.set_default_device(config.get('device', 'cpu'))
problem, model = build(config)
device = config.get('device', 'cpu')
weights = args.weights or args.record.replace('.json', '.pt')
model.load_state_dict(torch.load(weights, map_location=device))
obj = {k: v for k, v in config.get('objective', {}).items() if k in ('beta', 'gamma', 'hypernet_l2')}
t0 = time.perf_counter()
history = []
if 'finetune_lbfgs' in config['stages']:
    history = stages.finetune_lbfgs(model, problem, tag=tag, **obj, **config['stages']['finetune_lbfgs'])
os.makedirs(args.out, exist_ok=True)
torch.save(model.state_dict(), os.path.join(args.out, f'{tag}.pt'))
ev = config.get('evaluate', {})
reports = evaluate(model, problem, ev.get('params', []), ev.get('samples', 64))
record = dict(config=config, finetune_seconds=time.perf_counter() - t0, history=history,
              calibration=calibration(reports),
              reports=[{k: v for k, v in vars(r).items() if k != 'cells'} for r in reports])
for r in record['reports']:
    r['l2'] = {k: (None if not np.isfinite(v) else v) for k, v in r['l2'].items()}
    print(r['l2'], flush=True)
with open(os.path.join(args.out, f'{tag}.json'), 'w') as f:
    json.dump(record, f, indent=1)

"""Write the record of a trained run whose evaluation failed (e.g. out of GPU memory).

The trainer saves <out>/<tag>.pt before evaluating; this rebuilds the model from the same
config and overrides, evaluates it (on CPU by default) and writes <out>/<tag>.json as the
trainer would. The training history is not recovered (it stays in the log).

    python scripts/finish_run.py CONFIG.yaml [key=value ...] tag=TAG --out DIR [--device cpu]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from braid.cli import apply_override  # noqa: E402
from braid.evaluate.metrics import calibration  # noqa: E402
from braid.train.trainer import _git_commit, build, dtype_of, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('overrides', nargs='*')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for item in a.overrides:
        apply_override(cfg, item)
    tag = cfg.get('tag', 'run')
    torch.set_default_dtype(dtype_of(cfg))
    torch.set_default_device(a.device)
    problem, model = build(cfg)
    model.load_state_dict(torch.load(os.path.join(a.out, f'{tag}.pt'), map_location=a.device))
    model.eval()
    ev = cfg.get('evaluate', {})
    reports = evaluate(model, problem, ev.get('params', []), ev.get('samples', 64),
                       refine=ev.get('refine', False))
    record = dict(config=cfg, commit=_git_commit(), train_seconds=None, history=None,
                  calibration=calibration(reports),
                  reports=[{k: v for k, v in vars(r).items() if k != 'cells'} for r in reports])
    for r in record['reports']:
        r['l2'] = {k: (None if not np.isfinite(v) else v) for k, v in r['l2'].items()}
    with open(os.path.join(a.out, f'{tag}.json'), 'w') as f:
        json.dump(record, f, indent=1)
    print('wrote', os.path.join(a.out, f'{tag}.json'))
    for r in record['reports']:
        print(r['param'], {k: (round(v, 4) if v is not None else None) for k, v in r['l2'].items()})
    print(record['calibration'])


if __name__ == '__main__':
    main()

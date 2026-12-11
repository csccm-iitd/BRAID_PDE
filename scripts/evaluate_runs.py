"""Re-evaluate saved runs (weights + record) without retraining, optionally with refinement.

    python scripts/evaluate_runs.py runs/final/bratu1d/b1d_s0 [...] --refine

Prints per-run raw and refined relative L2 per branch (mean over the evaluation params)
and writes <run>.eval.json next to each run.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from braid.train.trainer import build, dtype_of, evaluate  # noqa: E402


def _mean(values):
    """Mean over evaluation params, ignoring missing or non-finite entries (nan if none)."""
    v = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--refine', action='store_true')
    ap.add_argument('--samples', type=int, default=64)
    a = ap.parse_args()
    for run in a.runs:
        if run.endswith('.eval.json'):
            continue
        run = run[:-5] if run.endswith('.json') else run
        rec = json.load(open(run + '.json'))
        torch.set_default_dtype(dtype_of(rec['config']))
        problem, model = build(rec['config'])
        model.load_state_dict(torch.load(run + '.pt', map_location='cpu'))
        model.eval()
        params = rec['config'].get('evaluate', {}).get('params', [])
        reps = evaluate(model, problem, params, a.samples, refine=a.refine)
        names = sorted({n for r in reps for n in r.l2})
        out = {'raw_l2': {n: _mean([r.l2.get(n) for r in reps]) for n in names}}
        if a.refine:
            out['refined_l2'] = {n: _mean([getattr(r, 'l2_refined', {}).get(n) for r in reps]) for n in names}
        with open(run + '.eval.json', 'w') as f:
            json.dump(out, f, indent=1)
        shown = {k: {n: f'{v:.2e}' for n, v in d.items()} for k, d in out.items()}
        print(os.path.basename(run), json.dumps(shown))


if __name__ == '__main__':
    main()

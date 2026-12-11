"""Summarise run records by configuration (tag minus the trailing _s<seed>).

    python scripts/summarize_runs.py runs/final/bratu2d [more dirs ...]

Per configuration: seeds with every target branch recovered at every parameter value,
mean relative L2 per branch, held-out-temperature coverage of the 90% interval, NLL,
CRPS and training time.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np


def main():
    for root in sys.argv[1:]:
        groups = defaultdict(list)
        for f in sorted(glob.glob(os.path.join(root, '*.json'))):
            if f.endswith('.eval.json'):
                continue
            groups[re.sub(r'_s\d+$', '', os.path.basename(f)[:-5])].append(json.load(open(f)))
        print(f'\n== {root}')
        for cfg, recs in sorted(groups.items()):
            full = sum(all(all(r['recovered'].values()) for r in rec['reports']) for rec in recs)
            names = sorted({n for rec in recs for r in rec['reports'] for n in r['l2']})
            l2 = {n: np.nanmean([np.nanmean([r['l2'][n] if r['l2'].get(n) is not None else np.nan
                                             for r in rec['reports']]) for rec in recs]) for n in names}
            cal = {k: np.nanmean([rec['calibration'].get(k, np.nan) for rec in recs])
                   for k in ('raw90', 'heldout90', 'nll_heldout', 'crps')}
            mins = np.mean([rec['train_seconds'] for rec in recs]) / 60
            l2s = '  '.join(f'{n} {v:.2e}' for n, v in l2.items())
            print(f'{cfg:14s} {full}/{len(recs)} all branches   L2 {l2s}   raw90 {cal["raw90"]:.2f}  '
                  f'held90 {cal["heldout90"]:.2f}  NLL {cal["nll_heldout"]:.2f}  CRPS {cal["crps"]:.2e}  '
                  f'{mins:.1f} min')


if __name__ == '__main__':
    main()

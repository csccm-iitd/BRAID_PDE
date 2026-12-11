"""Command line: train and evaluate from a YAML config, with dotted overrides.

    python -m braid.cli configs/bratu1d.yaml seed=3 stages.train_joint.steps=200 --out runs/bratu1d
"""
from __future__ import annotations

import argparse
import json

import yaml

from .train.trainer import run


def apply_override(cfg: dict, item: str) -> None:
    key, value = item.split('=', 1)
    *path, last = key.split('.')
    node = cfg
    for p in path:
        node = node.setdefault(p, {})
    node[last] = yaml.safe_load(value)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('overrides', nargs='*', help='dotted key=value pairs')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    for item in a.overrides:
        apply_override(cfg, item)
    record = run(cfg, a.out)
    summary = {'calibration': record['calibration'],
               'reports': [{k: r[k] for k in ('param', 'rho', 'l2', 'recovered', 'k_eff')}
                           for r in record['reports']]}
    print(json.dumps(summary, indent=1, default=str))


if __name__ == '__main__':
    main()

"""RB 2D refined fields against the finer references (references/fine_rb2d.py, 128 x 64).

Refined fields at 64 x 32 land on the same discrete root as the 64 x 32 references for every seed
(difference about 1e-14), so u_n is that reference. sd = |u_n − u_1.5n|, the 96 x 48 solve started
from u_n; temperature from the other parity half of the Ra grid, as scripts/refined_scores.py.

    python scripts/refined_scores_rb2d.py       (needs BRAID_DEDALUS or micromamba)
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refined_scores import score  # noqa: E402

from braid.physics.rayleigh_benard import RayleighBenard2D, run_dedalus_newton, spectral  # noqa: E402

RAS, STATES = (4500.0, 4750.0, 5000.0, 5250.0, 5500.0), ('n1b', 'n2', 'n3')


def at(d, pts):
    return np.stack([spectral.evaluate(d[k], d, pts) for k in ('u', 'w', 'T')], -1)


def cell(args):
    i, Ra, name, p, q = args
    L = p.L
    un = dict(np.load(f'references/rb2d/Ra{Ra:g}/rb2d_Ra{Ra:g}_L4_{name}.npz'))
    fine = dict(np.load(f'references/rb2d_fine/rb2d_Ra{Ra:g}_L4_{name}.npz'))
    N, Nz = 96, 48
    xs, zc = np.arange(N) * L / N, (np.arange(Nz) + 0.5) / Nz
    X, Z = np.meshgrid(xs, zc, indexing='ij')
    g = at(un, np.stack([X.ravel(), Z.ravel()], -1)).reshape(N, Nz, 3)
    um = run_dedalus_newton({'x': xs, 'z': zc, 'u': g[..., 0], 'w': g[..., 1], 'T': g[..., 2]}, Ra, L, N, Nz)
    mu, m, y = at(un, q).ravel(), at(um, q).ravel(), at(fine, q).ravel()
    y = np.asarray(p.align(mu, y))
    e = np.abs(mu - m)
    sd = np.maximum(np.maximum(e, 1e-3 * e.max()), 1e-13 * np.abs(mu).max())
    l2 = np.linalg.norm(mu - y) / np.linalg.norm(y)
    print(f'{Ra:g} {name}: L2 {l2:.2e}  gap {np.linalg.norm(mu - m) / np.linalg.norm(y):.2e}', flush=True)
    return i, dict(mu=mu, sd=sd, y=y, l2=l2)


def main():
    torch.set_default_dtype(torch.float64)
    p = RayleighBenard2D()
    q = p.evaluation_points().numpy()
    jobs = [(i, Ra, n, p, q) for i, Ra in enumerate(RAS) for n in STATES]
    with ThreadPoolExecutor(6) as ex:
        cells = list(ex.map(cell, jobs))
    print({k: f'{v:.3g}' for k, v in score(cells).items()}, f"L2 {np.mean([c['l2'] for _, c in cells]):.2e}")


if __name__ == '__main__':
    main()

"""RB 3D refined fields: Newton–Krylov on a 32² x 32 finite-volume grid from the predicted mean, the
48² x 48 solve started from that field, sd = |u_n − u_1.5n|. Scored against the Dedalus spectral
references (an independent solver), temperature from the other parity half of the Ra grid.

    python scripts/refined_scores_rb3d.py RUN [--ra 5000 ...]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refined_scores import score  # noqa: E402

from braid.train.trainer import component_mean  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402

RAS = (4500.0, 4750.0, 5000.0, 5250.0, 5500.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--ra', type=float, nargs='*', default=RAS)
    ap.add_argument('--n', type=int, nargs=2, default=(32, 48))
    a = ap.parse_args()
    p, m, _ = load_run(a.run)
    x, ch = p.evaluation_points().double(), list(p.eval_channels)
    n, n2 = a.n
    def grid(N):
        xs = np.arange(N) * p.L / N
        zc = (np.arange(N) + 0.5) / N
        return torch.as_tensor(np.stack(np.meshgrid(xs, xs, zc, indexing='ij'), -1).reshape(-1, 3))
    G2 = grid(n2)
    both = torch.cat([x, G2])
    cells = []
    for i, Ra in enumerate(a.ra):
        refs = {k: f(x)[:, ch] for k, f in p.references(Ra).items()}
        eta = p.to_eta(Ra)[0]
        for k in range(m.K):
            def mean_at(pts, k=k):
                with torch.no_grad():
                    return component_mean(m, eta, k, pts.to(x)).cpu()
            out, info = p.refine_field(mean_at, Ra, both, N=n, Nz=n)
            un = out[:len(x)]
            un_grid = out[len(x):]
            full = torch.zeros(len(G2), p.field_dim, dtype=x.dtype)
            full[:, ch] = un_grid[:, :len(ch)] if un_grid.shape[1] == len(ch) else un_grid[:, ch]
            um, info2 = p.refine_field(lambda pts, f=full: f, Ra, x, N=n2, Nz=n2)
            f = lambda u: (u[:, :len(ch)] if u.shape[1] == len(ch) else u[:, ch]).numpy().ravel()   # noqa: E731
            mu, mm = f(un), f(um)
            al = {r: np.asarray(p.align(mu, y.numpy().ravel())) for r, y in refs.items()}
            name = min(al, key=lambda r: np.linalg.norm(mu - al[r]))
            y = al[name]
            e = np.abs(mu - mm)
            sd = np.maximum(np.maximum(e, 1e-3 * e.max()), 1e-13 * np.abs(mu).max())
            l2 = np.linalg.norm(mu - y) / np.linalg.norm(y)
            print(f"{Ra:g} {name}: L2 {l2:.2e} gap {np.linalg.norm(mu - mm) / np.linalg.norm(y):.2e} "
                  f"conv {info['converged']},{info2['converged']}", flush=True)
            cells.append((i, dict(mu=mu, sd=sd, y=y, l2=l2)))
    print({k: f'{v:.3g}' for k, v in score(cells).items()}, f"L2 {np.mean([c['l2'] for _, c in cells]):.2e}", flush=True)


if __name__ == '__main__':
    main()

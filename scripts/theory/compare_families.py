"""Fit one variational family to the exact toy Gibbs target and score it.

Scores, all against exact quantities from the grid:
  kl_bound   F + log Z: an upper bound on KL(q || p_β) (exact up to Monte
             Carlo error for 'full' and 'flow'; for 'bridge' it includes the
             Girsanov gap, as BRAID's own objective does)
  w_error    total-variation distance between the branch weights of q and
             of p_β (mass of each energy basin)
  ed_basin   energy distance between q and p_β inside each basin, divided by
             the exact within-basin spread E|Y - Y'| (scale-free)

    python scripts/theory/compare_families.py --lam 3.0 --beta 10 --kind bridge --K 2 \
        --horizon 1.0 --steps 8 --seed 0 --out runs/theory/families
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.toy.bratu_manifold import BratuManifold, Grid  # noqa: E402
from braid.toy.families import Mixture, energy_distance, fit, spread  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lam', type=float, default=3.0)
    p.add_argument('--beta', type=float, default=10.0)
    p.add_argument('--kind', default='full', choices=['diag', 'full', 'bridge', 'flow'])
    p.add_argument('--K', type=int, default=2)
    p.add_argument('--horizon', type=float, default=1.0)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--ref-rate', type=float, default=1.0)
    p.add_argument('--learn-rate', action='store_true')
    p.add_argument('--informed', action='store_true')
    p.add_argument('--aux', action='store_true', help='learned branch classifier r(b|z)')
    p.add_argument('--iters', type=int, default=4000)
    p.add_argument('--lr', type=float, default=5e-3)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--anneal', type=float, default=0.4,
                   help='fraction of training over which β ramps up from β/100 (0: off)')
    p.add_argument('--n-eval', type=int, default=4000)
    p.add_argument('--out', default='runs/theory/families')
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    tag = a.tag or (f'lam{a.lam}_beta{a.beta:g}_{a.kind}_K{a.K}'
                    + (f'_T{a.horizon:g}_N{a.steps}_r{a.ref_rate:g}' + ('L' if a.learn_rate else '')
                       + ('I' if a.informed else '') if a.kind == 'bridge' else '')
                    + ('' if a.anneal > 0 else '_noanneal') + ('_aux' if a.aux else '') + f'_s{a.seed}')

    m = BratuManifold(lam=a.lam)
    g = Grid(m, lo=(-3.0, -3.5), hi=(2.5, 3.5), n=351)
    ex = g.exact(a.beta)
    K_true = len(ex['rho'])
    init = [[0.0, 0.0]] if a.K == 1 else [[-1.0 + 2.0 * k / (a.K - 1), 0.0] for k in range(a.K)]
    q = Mixture(a.K, a.kind, init_means=init, steps=a.steps, horizon=a.horizon,
                ref_rate=a.ref_rate, learn_rate=a.learn_rate, informed=a.informed, aux=a.aux)

    t0 = time.time()
    hist = fit(q, m.energy, a.beta, iters=a.iters, lr=a.lr, n=a.batch, anneal=a.anneal, log_every=50)
    train_s = time.time() - t0

    with torch.no_grad():
        F = float(np.mean([float(q.free_energy(m.energy, a.beta, a.n_eval)[0]) for _ in range(5)]))
        Q, Qb = q.draw(a.n_eval)   # score_fn stays bound to the target β after free_energy
        P = g.sample_exact(a.beta, a.n_eval)
    lq, lp = g.basin_of(Q), g.basin_of(P)
    w_q = np.array([float((lq == k).double().mean()) for k in range(K_true)])
    ed = []
    for k in range(K_true):
        Pk, Qk = P[lp == k], Q[lq == k]
        ed.append(energy_distance(Qk[:2000], Pk[:2000]) / spread(Pk[:2000])
                  if len(Qk) > 20 and len(Pk) > 20 else float('nan'))
    res = dict(args=vars(a), tag=tag, train_s=train_s, F=F, log_Z=ex['log_Z'],
               kl_bound=F + ex['log_Z'], rho_exact=ex['rho'].tolist(), rho_q=q.rho().tolist(),
               w_q=w_q.tolist(), w_error=float(0.5 * np.abs(w_q - ex['rho']).sum()),
               ed_basin=ed,
               ref_rate=torch.exp(q.log_rate).tolist() if a.kind == 'bridge' else None,
               ed_total=energy_distance(Q[:2000], P[:2000]) / spread(P[:2000]),
               hist=[dict(it=h['it'], F=h['F'], beta=h['beta'], rho=h['rho'].tolist(),
                          mu=h['mu'].tolist()) for h in hist])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, tag + '.json'), 'w') as f:
        json.dump(res, f)
    np.savez_compressed(os.path.join(a.out, tag + '.npz'), Q=Q.numpy(), Qb=Qb.numpy(), P=P.numpy())
    print(f'{tag}: {train_s:.0f}s KL<= {res["kl_bound"]:.3f} w_err {res["w_error"]:.3f} '
          f'ed {np.round(ed, 4).tolist()} rho_q {np.round(res["rho_q"], 3).tolist()} '
          f'exact {np.round(ex["rho"], 3).tolist()}')


if __name__ == '__main__':
    main()

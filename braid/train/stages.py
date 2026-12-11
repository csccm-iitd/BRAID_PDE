"""The three training stages.

pretrain_decoder   Fit the decoder's base weights w̄ to the physics at the nominal
                   parameter (residual + boundary). This gives a usable spectral
                   basis before any branch structure exists.

seed_branches      Give every branch component a distinct starting field by fitting
                   the branch bias (and the decoder) to solver-free seed fields,
                   A_k φ(x). The seed term fades out during the stage while the
                   physics term grows. Seeds only break symmetry; their values
                   need not be accurate, only distinct.

train_joint        Minimise the free energy over the whole parameter range,

    F = E_η[ Σ_k ρ_k(η) E_{q(v|η,k)}( β ½|R|² + γ |B|² + w_kl KL_v ) + w_kl KL(ρ || U)
             − w_ent H(ρ) ] + μ |ΔHyperNet|²,

                   with a KL warm-up w_kl, an entropy bonus w_ent that decays to a
                   floor, and the branch expectation taken either exactly (sum over
                   the K branches) or with a straight-through Gumbel sample.
"""
from __future__ import annotations

import copy
import math
import time

import torch
from torch import Tensor

from ..model.braid import BRAID
from ..physics.base import Problem
from . import schedules
from .gauss_newton import JetResidual, basis_jets, gauss_newton, gauss_newton_blocks


def _points(x: Tensor, S: int) -> Tensor:
    """Per-sample copies of shared points, with gradients enabled: [S, N, d]."""
    return x[None].expand(S, *x.shape).clone().requires_grad_(True)


def _log(tag: str, msg: str) -> None:
    print(f'[{tag}] {msg}', flush=True)


def pretrain_decoder(model: BRAID, problem: Problem, steps: int = 800, lr: float = 1e-3,
                     w_residual: float = 0.01, w_boundary: float = 10.0, physics: bool = True,
                     clip: float = 5.0, tag: str = 'run') -> None:
    """physics=False fits the boundary conditions only (used when a trivial solution such
    as u = 0 would otherwise attract the decoder, e.g. Allen–Cahn)."""
    x_int, x_bnd = problem.collocation()
    param = torch.tensor([problem.nominal_param()])
    opt = torch.optim.Adam(model.decoder.parameters(), lr=lr)
    loss = torch.zeros(())
    t0 = time.perf_counter()
    for _ in range(steps):
        xi = _points(x_int, 1)
        w = model.decoder.base_weights[None]
        R = problem.residual(model.decoder(xi, w), xi, param)
        B = problem.boundary_loss(model.decoder(x_bnd[None], w), x_bnd[None], param).mean()
        loss = (w_residual * (R ** 2).mean() if physics else 0.0) + w_boundary * B
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), clip)
        opt.step()
    _log(tag, f'pretrain_decoder: loss {loss.item():.3e} ({time.perf_counter() - t0:.0f}s)')


def seed_branches(model: BRAID, problem: Problem, steps: int = 3000, lr: float = 2e-3,
                  param_grid: int = 4, w_seed: float = 5.0, seed_until: float = 0.7,
                  w_residual: tuple = (1e-4, 1e-2), w_boundary: float = 10.0,
                  train_decoder: bool = True, clip: float = 5.0, lbfgs: dict | None = None,
                  newton: dict | None = None, tag: str = 'run') -> None:
    """Fit each branch to its seed, then ramp in the physics (Adam). `lbfgs` (e.g.
    {fit_steps: 300, physics_steps: 600}) adds a quasi-Newton refinement at the end;
    `newton` (e.g. {pressure_steps: 8, steps: 20}) a Gauss–Newton solve after that."""
    x_int, x_bnd = problem.collocation()
    lo, hi = problem.param_range
    grid = torch.linspace(lo, hi, param_grid) if param_grid > 1 else torch.tensor([problem.nominal_param()])
    K = model.K
    trainable = {p: p.requires_grad for p in model.parameters()}   # restored afterwards
    for p in model.parameters():
        p.requires_grad_(False)
    params = list(model.bias.parameters()) + (list(model.decoder.parameters()) if train_decoder else [])
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    n_seeds = len(problem.seeds(float(grid[0])))
    if n_seeds != K:
        raise ValueError(f'the problem gives {n_seeds} seeds but the model has {K} branches; '
                         'set problem.seed_amplitudes to one value per branch')
    loss = torch.zeros(())
    t0 = time.perf_counter()
    for step in range(steps):
        f = step / steps
        param = grid[step % len(grid)].reshape(1)
        eta = problem.to_eta(param).expand(K, -1)
        b = torch.eye(K)
        xi = _points(x_int, K)
        w, _, _ = model.weights(eta, b, sample_h=False)
        u = model.decoder(xi, w)                                           # [K, N, f]
        seeds = torch.stack([s(x_int) for s in problem.seeds(float(param))])  # [K, N, f]
        R = problem.residual(u, xi, param.expand(K))
        B = problem.boundary_loss(model.decoder(x_bnd[None].expand(K, -1, -1), w),
                                  x_bnd[None].expand(K, -1, -1), param.expand(K))
        a = w_seed * max(0.0, 1.0 - f / seed_until)
        r = schedules.ramp(f, *w_residual, seed_until)
        ch = list(problem.seed_channels) if problem.seed_channels else slice(None)
        per_k = (a * ((u - seeds)[..., ch] ** 2).flatten(1).mean(1)
                 + r * (R ** 2).flatten(1).mean(1) + w_boundary * B)
        loss = per_k.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        if steps >= 4 and (step + 1) % (steps // 4) == 0:
            _log(tag, f'seed_branches {step + 1:5d}/{steps}  loss {loss.item():.3e}  '
                      f'seed weight {a:.2f}  ({time.perf_counter() - t0:.0f}s)')
    if lbfgs:
        _refine_seeds(model, problem, x_int, x_bnd, grid, w_boundary, tag, **lbfgs)
    if newton:
        _newton_seeds(model, problem, x_int, grid, tag, **newton)
    for p, flag in trainable.items():
        p.requires_grad_(flag)
    _log(tag, f'seed_branches: loss {loss.item():.3e} ({time.perf_counter() - t0:.0f}s)')


def seed_distinct(model: BRAID, problem: Problem, retries: int = 0, distinct_tol: float = 0.1,
                  tag: str = 'run', **seed_kwargs) -> None:
    """`seed_branches`, repeated from the same start with stronger seeding while two components sit
    on one solution: their means differ by less than `distinct_tol` (relative) across the seeding
    grid. A check on the model alone, no reference, applied to every run."""
    start = copy.deepcopy(model.state_dict())
    lo, hi = problem.param_range
    x = problem.evaluation_points()
    for attempt in range(retries + 1):
        kw = dict(seed_kwargs)
        if attempt:                                # hold the seeds longer before the physics takes over
            model.load_state_dict(start)
            kw['w_seed'] = kw.get('w_seed', 5.0) * 2 ** attempt
            kw['seed_until'] = min(0.95, kw.get('seed_until', 0.7) + 0.1 * attempt)
        seed_branches(model, problem, tag=tag, **kw)
        if not retries:
            return
        with torch.no_grad():
            means = torch.stack([torch.stack([component_field(model, problem.to_eta(p)[0], k, x)
                                              for k in range(model.K)])
                                 for p in (lo, 0.5 * (lo + hi), hi)])          # [P, K, N]
        gap = min(float(((means[:, i] - means[:, j]).flatten(1).norm(dim=1)
                         / means[:, i].flatten(1).norm(dim=1).clamp(min=1e-12)).max())
                  for i in range(model.K) for j in range(i + 1, model.K))
        _log(tag, f'seed_branches: smallest gap between components {gap:.3f} (attempt {attempt + 1})')
        if gap > distinct_tol:
            return
    _log(tag, 'seed_branches: components still coincide after all retries')


def component_field(model: BRAID, problem_eta: Tensor, k: int, x: Tensor) -> Tensor:
    """Mean field of component k at one η, from its mean weights."""
    eta = problem_eta.reshape(1, -1)
    w = model.mean_weights(eta, model.onehot(k, model.K, 1, eta))
    return model.decoder(x[None], w)[0]


def _refine_seeds(model: BRAID, problem: Problem, x_int: Tensor, x_bnd: Tensor,
                  grid: Tensor, w_boundary: float, tag: str, fit_steps: int = 300,
                  physics_steps: int = 600, history: int = 100) -> None:
    """Quasi-Newton refinement of the seeded branches (the standard Adam → L-BFGS step).

    For a fixed spectral basis, Adam is slow on the ill-conditioned map weights → fields; L-BFGS
    is not. First each branch is fitted to its seed (a least-squares problem), then the
    seed term is dropped and each branch solves the physics on its own, so the seeds act only
    as Newton initial guesses. Only the per-branch offsets are refined (with the shared base
    weights too, base + c and offsets − c would be a flat direction). Collocation points are
    fixed; the parameter is the grid's middle.
    """
    K = model.K
    params = list(model.bias.parameters())
    param = grid[len(grid) // 2].reshape(1)
    eta = problem.to_eta(param).expand(K, -1)
    b = torch.eye(K)
    xi = _points(x_int, K)
    xb = x_bnd[None].expand(K, -1, -1)
    ch = list(problem.seed_channels) if problem.seed_channels else slice(None)
    seeds = torch.stack([s(x_int) for s in problem.seeds(float(param))])[..., ch]

    def fields(x):
        w, _, _ = model.weights(eta, b, sample_h=False)
        return model.decoder(x, w)

    def seed_misfit():
        return (((fields(xi)[..., ch] - seeds) ** 2).flatten(1).mean(1)
                / (seeds ** 2).flatten(1).mean(1)).sum()

    def physics():
        R = problem.residual(fields(xi), xi, param.expand(K))
        B = problem.boundary_loss(fields(xb), xb, param.expand(K))
        return ((R ** 2).flatten(1).mean(1) + w_boundary * B).sum()

    for name, fn, steps in (('fit to seeds', seed_misfit, fit_steps),
                            ('physics', physics, physics_steps)):
        if steps <= 0:
            continue
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=steps, max_eval=2 * steps,
                                history_size=history, tolerance_grad=1e-12,
                                tolerance_change=1e-15, line_search_fn='strong_wolfe')

        def closure(fn=fn, opt=opt):
            opt.zero_grad()
            loss = fn()
            loss.backward()
            return loss
        before = fn().item()
        opt.step(closure)
        _log(tag, f'seed_branches L-BFGS ({name}): {before:.3e} -> {fn().item():.3e}')


def unseeded_weights(model: BRAID, problem: Problem, x: Tensor) -> Tensor:
    """0/1 mask of the decoder weights that move only channels the seeds leave free (e.g.
    the pressure in RB), found from the model by probing derivatives, not assumed."""
    ch = list(problem.seed_channels)
    free = [c for c in range(problem.field_dim) if c not in ch]
    probe = torch.randn(1, model.decoder.n_weights, dtype=x.dtype, device=x.device,
                        requires_grad=True)
    xx = x[None].clone().requires_grad_(True)
    u = model.decoder(xx, probe)
    g_free = torch.autograd.grad(u[..., free].pow(2).sum(), probe, retain_graph=True)[0]
    g_seed = torch.autograd.grad(u[..., ch].pow(2).sum(), probe)[0]
    return ((g_free.abs() > 0) & (g_seed == 0)).to(x.dtype)[0]


def _newton_seeds(model: BRAID, problem: Problem, x_int: Tensor, grid: Tensor, tag: str,
                  steps: int = 20, pressure_steps: int = 8, cg_iters: int = 200,
                  point_chunk: int = 0, jets: bool = True) -> None:
    """Gauss–Newton solve of each seeded branch on the physics residual.

    A Newton-type step heads for the nearest root, so a branch that a first-order method
    lets slide along a flat valley (the RB 3D square cell) stays put. The seeds carry no
    pressure, so the pressure-only weights are solved first with the rest frozen, then all
    weights together. Only the per-branch table rows move (bias_mode 'const'); needs exact
    boundary conditions, since the boundary loss is not a residual vector. `point_chunk` > 0
    assembles the Jacobian over chunks of that many points with direct solves
    (`gauss_newton_blocks`): peak memory of one chunk instead of all points. With `jets`, a
    decoder linear in its weights and a problem whose residual is a function of the field's
    jets (`problem.jets`, `residual_from_jets`), the basis jets are computed once and every
    Jacobian is exact without spatial autograd (`JetResidual`): direct solves, far faster.
    With a bias on several η nodes (`bias_nodes`), every node is solved at its own parameter,
    by continuation from the middle node outward, so the branch is followed in η."""
    if model.bias.mode != 'const':
        raise ValueError("newton seeding refines the per-branch table: needs bias_mode 'const'")
    if not getattr(problem, 'hard_constraints', False):
        raise ValueError('newton seeding needs hard_constraints (exact boundary conditions)')
    K, bias = model.K, model.bias
    mask = unseeded_weights(model, problem, x_int) if problem.seed_channels else None
    t0 = time.perf_counter()
    fast = jets and getattr(model.decoder, 'linear', False) and hasattr(problem, 'residual_from_jets')
    if fast:                         # basis jets, shared by all branches and nodes (same points)
        Phi = basis_jets(model.decoder, problem.jets, x_int, model.decoder.n_weights,
                         point_chunk=point_chunk if point_chunk > 0 else 500)
        _log(tag, f'seed_branches Gauss–Newton: basis jets {tuple(Phi.shape)} '
                  f'({time.perf_counter() - t0:.0f}s)')
    lo, hi = problem.param_range
    if bias.n_nodes == 1:
        order, params = [(0, None)], [grid[len(grid) // 2].reshape(1)]
    else:                            # continuation: the middle node first, then outward, each
        mid = bias.n_nodes // 2      # node started from its solved neighbour toward the middle
        order = [(mid, None)] + [(g, g + (1 if g < mid else -1))
                                 for g in sorted(set(range(bias.n_nodes)) - {mid}, key=lambda g: abs(g - mid))]
        params = [(lo + e * (hi - lo)).reshape(1) for e in bias.node_eta().to(x_int)]
        seeded = bias.rows(mid).detach().clone()     # the seeding stage fits at the nominal η
        with torch.no_grad():
            for g in range(bias.n_nodes):
                bias.rows(g).copy_(seeded)
    n_res = None
    for g, start in order:
        param = params[g]
        eta = problem.to_eta(param)
        if start is not None:
            with torch.no_grad():
                bias.rows(g).copy_(bias.rows(start))
        with torch.no_grad():
            rest = [model.mean_weights(eta, model.onehot(k, K, 1, eta))[0] - bias.rows(g)[k]
                    for k in range(K)]
        for k in range(K):
            def residual_on(x, k=k, param=param, rest=rest):
                def r(t):
                    xx = x[None].clone().requires_grad_(True)
                    R = problem.residual(model.decoder(xx, (rest[k] + t)[None]), xx, param)
                    return R.reshape(-1) / n_res ** 0.5             # energy of all points, as unsplit
                return r

            if n_res is None:
                with torch.enable_grad():
                    xx = x_int[None, :1].clone().requires_grad_(True)
                    per_point = problem.residual(model.decoder(xx, (rest[0] + bias.rows(g)[0])[None]),
                                                 xx, param).numel()
                n_res = per_point * len(x_int)
            if fast:
                def gfun(j, scale=n_res ** -0.5, param=param):
                    return problem.residual_from_jets(j, param) * scale
                blocks = [JetResidual(gfun, Phi, rest[k])]
            else:
                if point_chunk > 0 and getattr(problem, 'deflation', None) is not None:
                    # the deflation factor is a norm over the points it sees: per chunk it would differ
                    # from the unsplit residual. The jets path evaluates it on all points.
                    raise ValueError('point_chunk without jets cannot deflate (the norm would be per chunk); '
                                     'use jets=True or point_chunk=0')
                chunks = [x_int] if point_chunk <= 0 else list(torch.split(x_int, point_chunk))
                blocks = [residual_on(c) for c in chunks]

            def energy(t, blocks=blocks):
                with torch.enable_grad():
                    return sum(float((bl(t).detach() ** 2).sum()) for bl in blocks)

            t = bias.rows(g)[k].detach().clone()
            e0 = energy(t)
            if fast or point_chunk > 0:
                if mask is not None and pressure_steps:
                    gauss_newton_blocks(blocks, t, pressure_steps, mask=mask)
                hist = gauss_newton_blocks(blocks, t, steps)
            else:
                if mask is not None and pressure_steps:
                    gauss_newton(blocks[0], t, pressure_steps, cg_iters, mask=mask)
                hist = gauss_newton(blocks[0], t, steps, cg_iters)
            with torch.no_grad():
                bias.rows(g)[k].copy_(t)
            e1 = energy(t)
            at = '' if bias.n_nodes == 1 else f' at {float(param):g}'
            _log(tag, f'seed_branches Gauss–Newton, branch {k}{at}: energy {e0:.3e} -> {e1:.3e} '
                      f'({len(hist)} steps, {time.perf_counter() - t0:.0f}s)')


def train_joint(model: BRAID, problem: Problem, steps: int = 4000, lr: float = 1e-3,
                lr_final: float = 1e-4, beta: float = 0.05, gamma: float = 5.0,
                kl_warmup: float = 0.3, entropy: tuple = (0.1, 0.02), entropy_span: float = 0.5,
                hypernet_l2: float = 1e-3, branch_expectation: str = 'gumbel',
                gumbel_tau: tuple = (1.0, 0.3), params_per_step: int = 1,
                param_law: str = 'uniform', resample_every: int = 0, lr_warmup: float = 0.0,
                samples_per_step: int = 1, n_interior: int | None = None,
                frozen: tuple = (), clip: float = 1.0,
                log_every: int = 0, generator: torch.Generator | None = None,
                tag: str = 'run') -> list:
    """frozen: modules kept fixed during joint training, e.g. ('decoder', 'bias').
    param_law: how training parameters are drawn ('uniform' or 'chebyshev').
    resample_every: redraw the random collocation points every this many steps (0: fixed
    points), so the residual cannot be lowered by fitting one point set; needs a problem
    with a `points_seed`.
    lr_warmup: fraction of the steps over which the learning rate rises linearly from zero
    before the cosine decay (the hypernetwork starts untrained, and full Adam steps on it can
    throw stiff problems such as RB 3D far from the seeded state).
    n_interior: interior points per step for this stage (default: the problem's), e.g. fewer
    than the seeding refinement uses, since joint rows are many more."""
    n_seeding = getattr(problem, 'n_interior', None)
    if n_interior:
        problem.n_interior = int(n_interior)
    x_int, x_bnd = problem.collocation()
    if resample_every and not hasattr(problem, 'points_seed'):
        raise ValueError(f'{problem.name}: collocation points are fixed, cannot resample')
    seed0 = getattr(problem, 'points_seed', 0)
    K, P, S = model.K, params_per_step, samples_per_step
    for name in frozen:
        for p in getattr(model, name).parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    warm = int(lr_warmup * steps)

    def lr_factor(step):                       # linear warmup, then cosine from lr to lr_final
        if step < warm:
            return (step + 1) / warm
        c = 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        return lr_final / lr + (1 - lr_final / lr) * c
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    history, t0 = [], time.perf_counter()
    log_every = log_every or max(1, steps // 20)
    for step in range(steps):
        f = step / steps
        w_kl = schedules.linear_warmup(f, kl_warmup)
        w_ent = schedules.decay_to_floor(f, *entropy, entropy_span)
        if resample_every and step and step % resample_every == 0:
            problem.points_seed = seed0 + step
            x_int, x_bnd = problem.collocation()
        param = problem.sample_params(P, generator, param_law)            # [P]
        eta = problem.to_eta(param)                                        # [P, p]
        rho = model.branch.probs(eta)                                      # [P, K]

        if branch_expectation == 'exact':
            b = torch.eye(K).repeat(P * S, 1)                              # rows: (p, s, k)
            rows = P * S * K
            weight = rho.repeat_interleave(S, 0).reshape(-1) / (P * S)     # ρ_pk / (P S)
            row_param = param.repeat_interleave(S * K)
            row_eta = eta.repeat_interleave(S * K, 0)
        else:
            tau = schedules.linear_anneal(f, *gumbel_tau)
            b = model.branch.gumbel(eta.repeat_interleave(S, 0), tau)      # rows: (p, s)
            rows = P * S
            weight = torch.full((rows,), 1.0 / rows)
            row_param = param.repeat_interleave(S)
            row_eta = eta.repeat_interleave(S, 0)

        xi = _points(x_int, rows)
        w, kl_v, delta = model.weights(row_eta, b)
        R = problem.residual(model.decoder(xi, w), xi, row_param)
        xb = x_bnd[None].expand(rows, -1, -1)
        B = problem.boundary_loss(model.decoder(xb, w), xb, row_param)
        energy = beta * 0.5 * (R ** 2).flatten(1).mean(1) + gamma * B
        per_row = energy + w_kl * kl_v + hypernet_l2 * (delta ** 2).sum(-1)
        kl_b = model.branch.kl_uniform(rho).mean()
        ent = -(rho * torch.log(rho + 1e-12)).sum(-1).mean()
        loss = (weight * per_row).sum() + w_kl * kl_b - w_ent * ent

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            rec = dict(step=step, loss=loss.item(), energy=(weight * energy).sum().item(),
                       kl_v=(weight * kl_v).sum().item(), kl_b=kl_b.item(),
                       rho=rho.detach().mean(0).tolist())
            history.append(rec)
            _log(tag, f'train_joint {step:5d}/{steps}  loss {rec["loss"]:.3e}  energy '
                      f'{rec["energy"]:.3e}  kl_v {rec["kl_v"]:.3e}  rho '
                      f'{[round(r, 2) for r in rec["rho"]]}')
    if resample_every:
        problem.points_seed = seed0
    if n_interior:
        problem.n_interior = n_seeding
    _log(tag, f'train_joint done ({time.perf_counter() - t0:.0f}s)')
    return history


def finetune_lbfgs(model: BRAID, problem: Problem, steps: int = 300, beta: float = 0.05,
                   gamma: float = 5.0, hypernet_l2: float = 1e-3, n_params: int = 8,
                   samples: int = 2, entropy_floor: float = 0.0, lr: float = 1.0, seed: int = 0,
                   unfreeze: tuple = (), tag: str = 'run', **_) -> list:
    """Final training stage: L-BFGS on the free energy (the standard Adam → L-BFGS schedule).

    The stochastic parts are fixed, so the objective is deterministic and L-BFGS applies:
    an evenly spaced grid of n_params parameter values, the exact expectation over branches
    (weights ρ), and `samples` fixed latent draws per (parameter, branch). The KL terms enter
    at full weight. Parameters frozen in joint training stay frozen. Extra objective keys
    (warm-up schedules) are accepted and ignored. `unfreeze` lists modules frozen in joint
    training to fine-tune here as well (e.g. ('decoder',)).
    """
    x_int, x_bnd = problem.collocation()
    K, S = model.K, samples
    lo, hi = problem.param_range
    param = torch.linspace(lo, hi, n_params)
    eta = problem.to_eta(param)
    for name in unfreeze:
        for p in getattr(model, name).parameters():
            p.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.LBFGS(params, lr=lr, max_iter=steps, history_size=50, tolerance_grad=1e-12,
                            tolerance_change=1e-15, line_search_fn='strong_wolfe')
    rows = n_params * S * K
    row_param = param.repeat_interleave(S * K)
    row_eta = eta.repeat_interleave(S * K, 0)
    b = torch.eye(K).repeat(n_params * S, 1)
    t0, history = time.perf_counter(), []

    def objective():
        rho = model.branch.probs(eta)                                      # [P, K]
        weight = rho.repeat_interleave(S, 0).reshape(-1) / (n_params * S)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)                                        # fixed latent draws
            w, kl_v, delta = model.weights(row_eta, b)
        xi = _points(x_int, rows)
        R = problem.residual(model.decoder(xi, w), xi, row_param)
        xb = x_bnd[None].expand(rows, -1, -1)
        B = problem.boundary_loss(model.decoder(xb, w), xb, row_param)
        energy = beta * 0.5 * (R ** 2).flatten(1).mean(1) + gamma * B
        per_row = energy + kl_v + hypernet_l2 * (delta ** 2).sum(-1)
        ent = -(rho * torch.log(rho + 1e-12)).sum(-1).mean()
        loss = (weight * per_row).sum() + model.branch.kl_uniform(rho).mean() - entropy_floor * ent
        return loss, (weight * energy).sum()

    def closure():
        opt.zero_grad()
        loss, _ = objective()
        loss.backward()
        return loss

    loss0, e0 = objective()
    opt.step(closure)
    loss1, e1 = objective()
    history.append(dict(loss_before=loss0.item(), loss_after=loss1.item(), energy_before=e0.item(),
                        energy_after=e1.item()))
    _log(tag, f'finetune_lbfgs: loss {loss0.item():.3e} -> {loss1.item():.3e}  energy {e0.item():.3e} -> '
              f'{e1.item():.3e}  ({time.perf_counter() - t0:.0f}s)')
    return history

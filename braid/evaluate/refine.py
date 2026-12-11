"""Refinement of a branch's posterior mean (post-processing, physics only, no data).

The mean field of one branch is projected onto a basis that satisfies the homogeneous
Dirichlet conditions, and its coefficients are then driven to a root of the PDE residual
by a damped Gauss–Newton (Levenberg–Marquardt) iteration:

    c₀ = projection of the BRAID mean,   c ← c − (JᵀJ + μ diag JᵀJ)⁻¹ Jᵀ R(c).

This is a Newton solve started from BRAID's answer: it converges to the solution in
whose basin BRAID's mean lies, so it sharpens a branch BRAID found but cannot find one
it missed. Raw and refined errors are reported side by side, together with how far the
refinement moved the field.

Bases (`problem.refine_basis = (kind, n)`):
  'sine'  sin(iπx) (tensor product in 2D). Spectral when the odd extension is smooth
          (e.g. Allen–Cahn, where u'' = 0 on the wall); algebraic otherwise.
  'poly'  x(1 − x)·T_i(2x − 1) (tensor product in 2D), Chebyshev polynomials times a
          boundary bubble; spectral for smooth solutions such as Bratu.
Residuals are taken on an oversampled grid of Chebyshev–Gauss points, through a
second-order Taylor jet of the expansion, so second-order operators are exact there.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor


def _cheb_T(t: Tensor, n: int) -> Tensor:
    """T_0..T_{n-1}(t) by recurrence (autograd-friendly): [N, n]."""
    out = [torch.ones_like(t), t]
    for _ in range(2, n):
        out.append(2 * t * out[-1] - out[-2])
    return torch.cat(out[:n], -1)


def factor(x: Tensor, kind: str, n: int) -> Tensor:
    """1D basis at x [N, 1]: [N, n], zero at 0 and 1."""
    if kind == 'sine':
        k = torch.arange(1, n + 1, dtype=x.dtype, device=x.device)
        return torch.sin(math.pi * x * k)
    if kind == 'poly':
        return x * (1 - x) * _cheb_T(2 * x - 1, n)
    raise ValueError(f'unknown basis {kind!r}')


def _outer(*mats: Tensor) -> Tensor:
    out = mats[0]
    for m in mats[1:]:
        out = (out[:, :, None] * m[:, None, :]).reshape(len(out), -1)
    return out


def basis(x: Tensor, kind: str, n: int) -> Tensor:
    """Tensor-product basis at points x [N, d]: [N, n^d], zero on the boundary of [0, 1]^d."""
    return _outer(*(factor(x[:, i:i + 1], kind, n) for i in range(x.shape[1])))


def _factor_derivatives(x: Tensor, kind: str, n: int) -> tuple[Tensor, Tensor, Tensor]:
    """1D basis and its first two derivatives at x [N, 1] (autograd, one pass per function)."""
    xi = x.clone().requires_grad_(True)
    f = factor(xi, kind, n)
    d1, d2 = [], []
    for j in range(n):
        g, = torch.autograd.grad(f[:, j].sum(), xi, create_graph=True)
        h, = torch.autograd.grad(g.sum(), xi, retain_graph=True)
        d1.append(g.detach())
        d2.append(h.detach())
    return f.detach(), torch.cat(d1, 1), torch.cat(d2, 1)


def jet_basis(x: Tensor, kind: str, n: int) -> dict:
    """Basis values, gradients and Hessian entries at x [N, d] (d = 1 or 2), precomputed."""
    F = [_factor_derivatives(x[:, i:i + 1], kind, n) for i in range(x.shape[1])]
    if len(F) == 1:
        return {(): F[0][0], (0,): F[0][1], (0, 0): F[0][2]}
    (fx, fx1, fx2), (fy, fy1, fy2) = F
    return {(): _outer(fx, fy), (0,): _outer(fx1, fy), (1,): _outer(fx, fy1),
            (0, 0): _outer(fx2, fy), (1, 1): _outer(fx, fy2), (0, 1): _outer(fx1, fy1)}


def jet_field(jet: dict, c: Tensor, x0: Tensor) -> tuple[Tensor, Tensor]:
    """A field whose value, gradient and Hessian at x0 equal those of Φ(x)c (second order).

    Returns (u [1, N, 1], x [1, N, d] requiring grad): autograd through it reproduces the
    exact derivatives of the basis expansion at x0, at the cost of matrix-vector products.
    """
    x = x0[None].clone().requires_grad_(True)
    dx = x[0] - x0
    u = jet[()] @ c
    for key, M in jet.items():
        if len(key) == 1:
            u = u + dx[:, key[0]] * (M @ c)
        elif len(key) == 2:
            i, j = key
            w = 0.5 if i == j else 1.0
            u = u + w * dx[:, i] * dx[:, j] * (M @ c)
    return u[None, :, None], x


def chebyshev_gauss(m: int, d: int, dtype=torch.float64) -> Tensor:
    """Tensor grid of m^d interior Chebyshev–Gauss points on [0, 1]^d."""
    g = 0.5 * (1 - torch.cos(math.pi * (torch.arange(m, dtype=dtype) + 0.5) / m))
    grids = torch.meshgrid(*([g] * d), indexing='ij')
    return torch.stack([a.reshape(-1) for a in grids], -1)


def refine_mean(problem, mean: Tensor, x_eval: Tensor, param: float, kind: str | None = None,
                n_basis: int | None = None, max_iter: int = 50, tol: float = 1e-12) -> tuple[Tensor, dict]:
    """Refine one branch's mean field (values at x_eval) for a zero-Dirichlet box problem."""
    d = x_eval.shape[1]
    default = getattr(problem, 'refine_basis', ('sine', 24 if d == 1 else 12))
    kind, n = kind or default[0], n_basis or default[1]
    dt = torch.float64
    xe, mu = x_eval.to(dt).cpu(), mean.to(dt).reshape(-1).cpu()
    Phi = basis(xe, kind, n)
    c0 = torch.linalg.lstsq(Phi, mu[:, None]).solution[:, 0]
    xc = chebyshev_gauss(int(math.ceil(1.5 * n)) + 4, d)
    p = torch.tensor([float(param)], dtype=dt)

    jet = jet_basis(xc, kind, n)                  # second-order operators only

    def R(c):
        u, xi = jet_field(jet, c, xc)
        return problem.residual(u, xi, p).reshape(-1)

    def jac(c):
        return torch.autograd.functional.jacobian(R, c)

    c, lam_lm = c0.clone(), 1e-3
    r = R(c).detach()
    res0, it = float(r.pow(2).mean().sqrt()), 0
    for _ in range(max_iter):
        it += 1
        J = jac(c).detach()
        A, g = J.T @ J, J.T @ r
        while True:
            step = torch.linalg.solve(A + lam_lm * torch.diag(torch.diag(A).clamp(min=1e-30)), -g)
            r_new = R(c + step).detach()
            if r_new.pow(2).sum() <= r.pow(2).sum() or lam_lm > 1e12:
                break
            lam_lm *= 10.0
        c, r = c + step, r_new
        lam_lm = max(lam_lm / 10.0, 1e-12)
        if float(step.norm()) < tol * (1.0 + float(c.norm())):
            break
    field = Phi @ c
    info = {'basis': f'{kind}{n}', 'iterations': it,
            'residual_before': res0, 'residual_after': float(r.pow(2).mean().sqrt()),
            'projection_error': float((Phi @ c0 - mu).norm() / mu.norm().clamp(min=1e-12)),
            'moved': float((field - Phi @ c0).norm() / (Phi @ c0).norm().clamp(min=1e-12))}
    return field.to(mean.dtype), info

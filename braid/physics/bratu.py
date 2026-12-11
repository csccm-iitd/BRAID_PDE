"""The Bratu problem  Δu + λ e^u = 0  in Ω,  u = 0 on ∂Ω, in 1D and 2D.

1D, Ω = (0, 1): for λ < λ_c ≈ 3.5138 there are two solutions, in closed form

    u(x) = -2 log cosh(θ (x - 1/2) / 2) + 2 log cosh(θ / 4),
    θ = sqrt(2λ) cosh(θ / 4)   (two roots θ_lower < θ_upper),

so references need no solver. The seeds are A_k sin(πx) with generic, fixed,
distinct amplitudes (no solve): the low amplitude seeds the lower branch and the
high amplitude the upper one.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from ..toy.bratu_manifold import branch_thetas
from .base import Problem, second_derivatives


def bratu1d_exact(lam: float, branch: str, x: Tensor) -> Tensor:
    """Closed-form lower or upper Bratu solution at x [N, 1] -> [N, 1]."""
    th = branch_thetas(lam)[0 if branch == 'lower' else 1]
    y = th * (x - 0.5) / 2
    return -2 * (torch.log(torch.cosh(y)) - math.log(math.cosh(th / 4)))


class Bratu1D(Problem):
    name = 'bratu1d'
    space_dim, field_dim, n_branches = 1, 1, 2
    refine_basis = ('poly', 32)

    def __init__(self, param_range=(1.5, 3.0), n_interior: int = 64,
                 seed_amplitudes=(0.3, 4.0)):
        self.param_range = tuple(param_range)
        self.n_interior = n_interior
        self.seed_amplitudes = tuple(seed_amplitudes)

    def evaluation_points(self, n=200):
        return torch.linspace(0.005, 0.995, n)[:, None]

    def collocation(self):
        x_int = torch.linspace(0.02, 0.98, self.n_interior)[:, None]
        x_bnd = torch.tensor([[0.0], [1.0]])
        return x_int, x_bnd

    def residual(self, u, x, param):
        _, uxx = second_derivatives(u[..., 0], x)
        return uxx[..., 0] + param[:, None] * torch.exp(u[..., 0])

    def boundary(self, u, x, param):
        return u[..., 0]

    def seeds(self, param):
        return [lambda x, a=a: a * torch.sin(math.pi * x) for a in self.seed_amplitudes]

    def references(self, param):
        return {b: (lambda x, b=b: bratu1d_exact(float(param), b, x)) for b in ('lower', 'upper')}


def chebyshev(N: int):
    """Chebyshev–Gauss–Lobatto points on [0, 1] (ascending) and d/dx there (Trefethen's cheb)."""
    k = np.arange(N + 1)
    t = np.cos(np.pi * k / N)
    c = np.where((k == 0) | (k == N), 2.0, 1.0) * (-1.0) ** k
    dT = t[:, None] - t[None, :]
    D = np.outer(c, 1.0 / c) / (dT + np.eye(N + 1))
    D -= np.diag(D.sum(1))
    return ((1.0 - t) / 2.0)[::-1].copy(), (-2.0 * D)[::-1, ::-1].copy()


def barycentric(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Interpolation matrix [len(x), len(nodes)] for Chebyshev–Gauss–Lobatto nodes."""
    N = len(nodes) - 1
    w = (-1.0) ** np.arange(N + 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    d = x[:, None] - nodes[None, :]
    exact = np.isclose(d, 0.0, atol=1e-14)
    d[exact] = 1.0
    B = w / d
    B /= B.sum(1, keepdims=True)
    rows = exact.any(1)
    B[rows] = exact[rows].astype(float)
    return B


@lru_cache(maxsize=64)
def bratu2d_reference(lam: float, branch: str, N: int = 48):
    """Newton solve of Δu + λe^u = 0 on the unit square by Chebyshev collocation.

    Spectral in each direction (convergence is algebraic but fast, limited by the weak
    corner singularity, where Δu = 0 from the walls meets Δu = −λ). Returns a function
    of points [M, 2] -> [M] (barycentric interpolation), or None if the branch is missed.
    """
    xs, D = chebyshev(N)
    D2 = (D @ D)[1:-1, 1:-1]
    n = N - 1
    I = np.eye(n)
    lap = np.kron(D2, I) + np.kron(I, D2)
    X, Y = np.meshgrid(xs[1:-1], xs[1:-1], indexing='ij')
    bump = (np.sin(math.pi * X) * np.sin(math.pi * Y)).ravel()
    for amp in ((0.1, 0.5, 1.0) if branch == 'lower' else (5.0, 4.0, 3.0, 2.5, 6.0, 7.0)):
        u, converged = amp * bump, False
        for _ in range(100):
            with np.errstate(over='ignore', invalid='ignore'):
                F = lap @ u + lam * np.exp(u)
                J = lap + np.diag(lam * np.exp(u))
            if not np.all(np.isfinite(F)) or np.max(np.abs(u)) > 50:
                break
            du = np.linalg.solve(J, F)
            u = u - du
            if np.max(np.abs(du)) < 1e-13:
                converged = True
                break
        if not converged:
            continue
        if (np.max(np.abs(u)) < 1.5) == (branch == 'lower'):
            U = np.zeros((N + 1, N + 1))
            U[1:-1, 1:-1] = u.reshape(n, n)

            def f(pts, U=U):
                pts = np.asarray(pts, dtype=float)
                Bx, By = barycentric(xs, pts[:, 0]), barycentric(xs, pts[:, 1])
                return np.einsum('mi,ij,mj->m', Bx, U, By)
            return f
    return None


class Bratu2D(Problem):
    name = 'bratu2d'
    space_dim, field_dim, n_branches = 2, 1, 2
    refine_basis = ('poly', 20)

    def __init__(self, param_range=(3.0, 6.5), n_side: int = 24, n_boundary_side: int = 24,
                 seed_amplitudes=(0.5, 3.0)):
        self.param_range = tuple(param_range)
        self.n_side, self.n_boundary_side = n_side, n_boundary_side
        self.seed_amplitudes = tuple(seed_amplitudes)

    def evaluation_points(self, n=41):
        g = torch.linspace(0.02, 0.98, int(n))
        gx, gy = torch.meshgrid(g, g, indexing='ij')
        return torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)

    def collocation(self):
        x_int = self.evaluation_points(self.n_side)
        t = torch.linspace(0.0, 1.0, self.n_boundary_side)
        z, o = torch.zeros_like(t), torch.ones_like(t)
        x_bnd = torch.cat([torch.stack(p, -1) for p in ((t, z), (t, o), (z, t), (o, t))])
        return x_int, x_bnd

    def residual(self, u, x, param):
        _, hdiag = second_derivatives(u[..., 0], x)
        return hdiag.sum(-1) + param[:, None] * torch.exp(u[..., 0])

    def boundary(self, u, x, param):
        return u[..., 0]

    def seeds(self, param):
        return [lambda x, a=a: a * (torch.sin(math.pi * x[:, :1]) * torch.sin(math.pi * x[:, 1:]))
                for a in self.seed_amplitudes]

    def references(self, param):
        out = {}
        for branch in ('lower', 'upper'):
            f = bratu2d_reference(round(float(param), 10), branch)
            if f is not None:
                out[branch] = (lambda x, f=f: torch.as_tensor(f(x.cpu().numpy()), dtype=x.dtype,
                                                              device=x.device)[:, None])
        return out

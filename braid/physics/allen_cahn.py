"""Allen–Cahn  −ε u'' + u(u² − 1) = 0  on (0, 1),  u(0) = u(1) = 0.

The trivial state bifurcates at ε_n = 1 / (nπ)²: for ε < ε_n the pair ±u_n
(n half-waves, n − 1 interior zeros) exists, so at ε = 0.01 there are seven exact
solutions (0, ±u_1, ±u_2, ±u_3). The paper's targets are ±u_1; references for
every solution are computed for evaluation (scipy solve_bvp from sin(nπx) guesses,
accepted only with the right number of zeros). Seeds are ±sin(πx), with no solve.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from scipy.integrate import solve_bvp

from .base import Problem, second_derivatives


def _solve_mode(eps: float, n: int, sign: int):
    def fun(x, y):
        return np.vstack([y[1], y[0] * (y[0] ** 2 - 1.0) / eps])

    def bc(ya, yb):
        return np.array([ya[0], yb[0]])

    x = np.linspace(0.0, 1.0, 2001)
    for amp in (1.0, 0.8, 0.5, 1.2):
        g = sign * amp * np.sin(n * math.pi * x)
        y0 = np.vstack([g, sign * amp * n * math.pi * np.cos(n * math.pi * x)])
        sol = solve_bvp(fun, bc, x, y0, tol=1e-9, max_nodes=200000)
        if not sol.success:
            continue
        u = sol.sol(x)[0]
        zeros = int(np.sum(np.diff(np.sign(u[5:-5])) != 0))
        if np.max(np.abs(u)) > 0.05 and zeros == n - 1 and np.sign(u[len(x) // (2 * n)]) == sign:
            return sol
    return None


@lru_cache(maxsize=64)
def allen_cahn_solutions(eps: float, n_max: int = 8):
    """{name: solution} for every solution existing at ε: '0', '+1', '-1', '+2', ..."""
    sols = {'0': None}
    for n in range(1, n_max + 1):
        if eps >= 1.0 / (n * math.pi) ** 2:
            break
        for sign, s in ((1, '+'), (-1, '-')):
            sol = _solve_mode(eps, n, sign)
            if sol is not None:
                sols[f'{s}{n}'] = sol
    return sols


class AllenCahn1D(Problem):
    name = 'allen_cahn1d'
    space_dim, field_dim, n_branches = 1, 1, 2
    target_branches = ('-1', '+1')
    refine_basis = ('sine', 48)

    def __init__(self, param_range=(0.005, 0.02), n_interior: int = 400,
                 seed_amplitudes=(-1.0, 1.0), boundary_features: tuple = ()):
        self.param_range = tuple(param_range)
        self.n_interior = n_interior
        self.seed_amplitudes = tuple(seed_amplitudes)
        # Multi-scale boundary-layer inputs tanh(x/δ), tanh((1−x)/δ) for fixed widths δ
        # (independent of ε): the hypernetwork combines them into the ε-dependent layer.
        self.boundary_features = tuple(float(d) for d in boundary_features)
        self.hard_constraints = bool(self.boundary_features)
        self.encoded_dim, self.raw_dim = 1 + 2 * len(self.boundary_features), 1

    def encode(self, x):
        feats = [x]
        for d in self.boundary_features:
            feats += [torch.tanh(x / d), torch.tanh((1 - x) / d)]
        return torch.cat(feats, -1)

    def assemble(self, raw, x, create_graph=True):
        return raw

    def evaluation_points(self, n=200):
        return torch.linspace(0.01, 0.99, n)[:, None]

    def collocation(self):
        x_int = torch.linspace(0.0025, 0.9975, self.n_interior)[:, None]
        return x_int, torch.tensor([[0.0], [1.0]])

    def residual(self, u, x, param):
        _, uxx = second_derivatives(u[..., 0], x)
        v = u[..., 0]
        return -param[:, None] * uxx[..., 0] + v * (v ** 2 - 1.0)

    def boundary(self, u, x, param):
        return u[..., 0]

    def seeds(self, param):
        return [lambda x, a=a: a * torch.sin(math.pi * x) for a in self.seed_amplitudes]

    def references(self, param):
        sols = allen_cahn_solutions(round(float(param), 10))

        def make(sol):
            if sol is None:
                return lambda x: torch.zeros_like(x)
            return lambda x: torch.as_tensor(sol.sol(x[:, 0].cpu().numpy())[0],
                                             dtype=x.dtype, device=x.device)[:, None]
        return {name: make(sol) for name, sol in sols.items()}

"""Problem interface and derivative helpers.

A Problem supplies everything the trainer needs about one parametric PDE family,
without any solution data:

  - the physical parameter range and its normalisation to η ∈ [0, 1]^p;
  - collocation points (interior and boundary);
  - the residual R[u](x; param) and boundary residual B[u](x; param);
  - solver-free seed fields, one per branch, used only to break the symmetry
    between branch components before joint training;

and, for evaluation only, the known reference solutions at a parameter value.

Fields are batched: u has shape [S, N, field_dim] and the points x [S, N, d], one
copy per sample with requires_grad set, so a single backward pass yields every
sample's derivatives.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor


def grad(u: Tensor, x: Tensor) -> Tensor:
    """∇u for scalar u [S, N] w.r.t. per-sample points x [S, N, d] -> [S, N, d]."""
    g, = torch.autograd.grad(u.sum(), x, create_graph=True)
    return g


def deflate_trivial(R: Tensor, v: Tensor, scale: float) -> Tensor:
    """Deflation of the trivial state v = 0 (Farrell, Birkisson & Funke 2015, with p = 2 and
    shift σ = 1): R [S, N, E] is multiplied by 1 + (scale / ‖v‖)², ‖v‖ the RMS of v [S, N, C]
    over points and channels. Every other zero of R is kept, but small-amplitude fields no
    longer have small residuals, so v → 0 stops attracting the fit."""
    norm2 = (v ** 2).mean((-2, -1)).clamp_min(1e-12)
    return R * (1 + scale ** 2 / norm2)[:, None, None]


def second_derivatives(u: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
    """(∇u [S, N, d], diag of the Hessian [S, N, d]) for scalar u [S, N]."""
    g = grad(u, x)
    diag = torch.stack([grad(g[..., i], x)[..., i] for i in range(x.shape[-1])], -1)
    return g, diag


def laplacian(u: Tensor, x: Tensor) -> Tensor:
    return second_derivatives(u, x)[1].sum(-1)


class Problem:
    name: str = 'problem'
    space_dim: int = 1
    field_dim: int = 1
    param_range: tuple = (0.0, 1.0)
    n_branches: int = 2
    target_branches: tuple | None = None    # references the method targets (None: all)
    seed_channels: tuple | None = None      # field channels the seeds constrain (None: all)
    eval_channels: tuple | None = None      # field channels scored against references (None: all)

    # -- parameters ----------------------------------------------------------
    def to_eta(self, param) -> Tensor:
        lo, hi = self.param_range
        p = torch.as_tensor(param, dtype=torch.get_default_dtype())
        return ((p - lo) / (hi - lo)).reshape(-1, 1)

    def sample_params(self, n: int, generator: torch.Generator | None = None,
                      law: str = 'uniform') -> Tensor:
        """law='chebyshev' draws from the arcsine density, which puts more samples near the
        ends of the range (where branches approach a fold and the fit is hardest)."""
        lo, hi = self.param_range
        r = torch.rand(n, generator=generator)
        if law == 'chebyshev':
            r = 0.5 * (1 - torch.cos(math.pi * r))
        elif law != 'uniform':
            raise ValueError(f'unknown parameter law {law!r}')
        return lo + (hi - lo) * r

    def nominal_param(self) -> float:
        return 0.5 * sum(self.param_range)

    # -- to implement --------------------------------------------------------
    def evaluation_points(self, n: int) -> Tensor:
        """Points where posterior samples are compared with the references."""
        raise NotImplementedError

    def collocation(self) -> tuple[Tensor, Tensor]:
        """(x_interior [N, d], x_boundary [N_b, d])."""
        raise NotImplementedError

    def residual(self, u: Tensor, x: Tensor, param: Tensor) -> Tensor:
        """Interior residual [S, N(, c)] for u [S, N, f] at x [S, N, d]; param [S]."""
        raise NotImplementedError

    def boundary(self, u: Tensor, x: Tensor, param: Tensor) -> Tensor:
        """Boundary residual [S, N_b(, c)] (zero for exact boundary conditions)."""
        raise NotImplementedError

    def boundary_loss(self, u: Tensor, x: Tensor, param: Tensor) -> Tensor:
        """Per-sample boundary loss [S]; by default the mean square of `boundary`."""
        return (self.boundary(u, x, param) ** 2).flatten(1).mean(1)

    def seeds(self, param: float) -> list[Callable[[Tensor], Tensor]]:
        """One solver-free seed field per branch, each mapping x [N, d] -> u [N, f]."""
        raise NotImplementedError

    def references(self, param: float) -> dict[str, Callable[[Tensor], Tensor]]:
        """All known solutions at this parameter (evaluation only): name -> u(x)."""
        raise NotImplementedError

    def refine_field(self, mean_at: Callable[[Tensor], Tensor], param: float,
                     x_eval: Tensor) -> tuple[Tensor, dict]:
        """Refine one branch's mean (physics only), returned at x_eval as [N, eval channels].

        mean_at(points) -> [M, field_dim] evaluates the branch's posterior mean. The default
        is the spectral Newton refinement for zero-Dirichlet box problems (refine.py);
        problems with other structure (e.g. convection) override it.
        """
        from ..evaluate.refine import refine_mean
        with torch.no_grad():
            mu = mean_at(x_eval)[:, 0]
        field, info = refine_mean(self, mu, x_eval, param)
        return field[:, None], info

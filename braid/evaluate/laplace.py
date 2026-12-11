"""Laplace posterior over decoder weights at one branch:  q(w) = N(w*, Σ),

    Σ = (β JᵀJ + α I)⁻¹  on the complement of the symmetry directions,

with J the Jacobian of the residual vector at the branch's weights w* (the Gauss–Newton
Hessian of ½‖r‖², exact at a root) and β the inverse temperature of the energy. Directions
along which the equations are invariant (horizontal translations, the pressure gauge) have
zero curvature: the state is undetermined there by construction, so they are projected
out, i.e. the uncertainty is reported modulo symmetry, as the errors are.

For a field linear in w, u(x) = G(x) w, the posterior std is exact: sd(x)² = diag(G Σ Gᵀ).

    H = gauss_newton_matrix(residual, w)
    sd = laplace_std(G, H, beta, null=[t_x, t_y])
"""
from __future__ import annotations

from collections.abc import Callable

import torch


def jacobian(residual: Callable[[torch.Tensor], torch.Tensor], w: torch.Tensor,
             chunk: int = 256) -> torch.Tensor:
    """J [m, n] of a residual that may itself use autograd, by batched Jacobian-vector
    products (the double-backward trick of `gauss_newton`)."""
    w0 = w.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        r = residual(w0).reshape(-1)
        u = torch.zeros_like(r, requires_grad=True)
        JTu, = torch.autograd.grad(r, w0, u, create_graph=True)
        eye = torch.eye(w.numel(), dtype=w.dtype, device=w.device)
        cols = [torch.autograd.grad(JTu, u, eye[i:i + chunk], retain_graph=True,
                                    is_grads_batched=True)[0] for i in range(0, w.numel(), chunk)]
    return torch.cat(cols).T


def gauss_newton_matrix(residual, w, chunk: int = 256) -> torch.Tensor:
    J = jacobian(residual, w, chunk)
    return J.T @ J


def null_basis(null: list[torch.Tensor], n: int, like: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis [n, r] of span(null); zero or linearly dependent vectors add nothing
    (a QR would turn them into an arbitrary extra direction)."""
    if not null:
        return like.new_zeros(n, 0)
    N = torch.stack([v.reshape(-1).to(like) for v in null], 1)
    U, s, _ = torch.linalg.svd(N, full_matrices=False)
    tol = max(N.shape) * torch.finfo(like.dtype).eps * s.max().clamp_min(torch.finfo(like.dtype).tiny)
    return U[:, s > tol] if s.max() > 0 else like.new_zeros(n, 0)


def null_projector(null: list[torch.Tensor], n: int, like: torch.Tensor) -> torch.Tensor:
    """Orthogonal projector onto the complement of span(null)."""
    Q = null_basis(null, n, like)
    return torch.eye(n, dtype=like.dtype, device=like.device) - Q @ Q.T


def laplace_covariance(H: torch.Tensor, beta: float, alpha: float = 0.0,
                       null: list[torch.Tensor] | None = None) -> torch.Tensor:
    """Σ = P (β P H P + α I)⁺ P: the inverse on range(P), zero along the null directions."""
    Q = null_basis(null or [], H.shape[0], H)
    P = torch.eye(H.shape[0], dtype=H.dtype, device=H.device) - Q @ Q.T
    A = beta * P @ H @ P + alpha * P
    A = 0.5 * (A + A.T)
    lam, V = torch.linalg.eigh(A)
    keep = torch.ones_like(lam, dtype=torch.bool)
    keep[torch.argsort((V.T @ Q).square().sum(-1), descending=True)[:Q.shape[1]]] = False
    if alpha <= 0:                              # pseudo-inverse of a singular H; with α > 0 every
        keep &= lam > lam.abs().max() * 1e-12   # eigenvalue on range(P) is ≥ α and is kept
    V = V[:, keep]
    return (V / lam[keep]) @ V.T


def laplace_std(G: torch.Tensor, H: torch.Tensor, beta: float, alpha: float = 0.0,
                null: list[torch.Tensor] | None = None) -> torch.Tensor:
    """Field std sqrt(diag(G Σ Gᵀ)) for a linear map G [N, n] from weights to field values."""
    S = laplace_covariance(H, beta, alpha, null)
    return torch.sqrt(((G @ S) * G).sum(-1).clamp_min(0))

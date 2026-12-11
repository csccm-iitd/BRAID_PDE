"""Sparse GP over parameter–branch space, in whitened form.

Inputs are X = (η, b) with η the normalised PDE parameter and b a one-hot branch
vector. The kernel is a product,

    k((η, b), (η', b')) = σ² · k_M52(η, η') · (c₀ + c₁ ⟨b, b'⟩),

with an ARD Matérn-5/2 kernel on η. M inducing inputs Z = (Z_η, Z_b) are learned.
Each of the d_h output channels has inducing values a = L v with
L = chol(K_ZZ + εI) and whitened v ~ N(0, I), so the latent the posterior acts
on is v ∈ R^{M × d_h} with a standard-normal prior. The SVGP conditional at a
query X is

    h | v ~ N( k_Xᵀ L⁻ᵀ v ,  k_XX − |L⁻¹ k_X|² ),

shared variance across channels. Everything is batched over S queries.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


def _matern52(r: Tensor) -> Tensor:
    s = math.sqrt(5.0) * r
    return (1.0 + s + s ** 2 / 3.0) * torch.exp(-s)


class SparseGP(nn.Module):
    def __init__(self, eta_dim: int, n_branches: int, n_inducing: int = 32, channels: int = 16,
                 jitter: float = 1e-4):
        super().__init__()
        self.M, self.channels, self.jitter = n_inducing, channels, jitter
        self.Z_eta = nn.Parameter(0.5 * torch.randn(n_inducing, eta_dim))
        Zb = torch.zeros(n_inducing, n_branches)
        Zb[torch.arange(n_inducing), torch.arange(n_inducing) % n_branches] = 1.0
        self.Z_b = nn.Parameter(Zb + 0.01 * torch.randn_like(Zb))     # branches round-robin
        self.log_lengthscale = nn.Parameter(torch.zeros(eta_dim))
        self.log_variance = nn.Parameter(torch.tensor(0.0))
        self.log_branch_base = nn.Parameter(torch.tensor(math.log(0.1)))
        self.log_branch_gain = nn.Parameter(torch.tensor(0.0))

    @property
    def latent_dim(self) -> int:
        return self.M * self.channels

    def kernel(self, eta1: Tensor, b1: Tensor, eta2: Tensor, b2: Tensor) -> Tensor:
        diff = (eta1[:, None] - eta2[None]) / torch.exp(self.log_lengthscale)
        r = torch.sqrt((diff ** 2).sum(-1) + 1e-12)
        kb = torch.exp(self.log_branch_base) + torch.exp(self.log_branch_gain) * (b1 @ b2.T)
        return torch.exp(self.log_variance) * _matern52(r) * kb

    def conditional(self, v: Tensor, eta: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        """v: [S, M, channels], eta: [S, eta_dim], b: [S, K] -> mean [S, channels], var [S]."""
        Kzz = self.kernel(self.Z_eta, self.Z_b, self.Z_eta, self.Z_b)
        L = torch.linalg.cholesky(Kzz + self.jitter * torch.eye(self.M, dtype=Kzz.dtype,
                                                                device=Kzz.device))
        kxz = self.kernel(eta, b, self.Z_eta, self.Z_b)                           # [S, M]
        A = torch.linalg.solve_triangular(L, kxz.T, upper=False).T                # [S, M] = (L⁻¹ k_X)ᵀ
        mean = torch.einsum('sm,smc->sc', A, v)
        kxx = torch.exp(self.log_variance) * (torch.exp(self.log_branch_base)
                                              + torch.exp(self.log_branch_gain) * (b * b).sum(-1))
        var = (kxx - (A ** 2).sum(-1)).clamp(min=1e-8)
        return mean, var

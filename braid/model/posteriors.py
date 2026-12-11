"""Variational posteriors: over the branch, and over the whitened GP latent.

BranchPosterior   q_ψ(b | η) = Cat(softmax(f_ψ(η))). The KL to the fixed uniform
                  prior is KL(ρ || U_K) = Σ_k ρ_k log(K ρ_k).

GaussianPosterior q_φ(v | η, b) = N(μ, diag σ² + U Uᵀ), U of rank r ≥ 0, amortised
                  by an MLP of the context c = (η, b). KL to N(0, I) is closed form
                  (matrix determinant lemma for r > 0).

BridgePosterior   q_φ(v | η, b) = law at time T of
                      V_0 ~ N(μ, diag σ²),
                      dV = [−λ V + g² s_φ(V, t, c)] dt + g dW,   g² = 2λ,
                  i.e. a learned drift on top of an Ornstein–Uhlenbeck reference
                  whose stationary law is the prior N(0, I). Integrated with
                  ETD-1 steps. Girsanov gives the path KL
                      KL(Q_φ || P_ref) = KL(V_0) + E ∫ (g²/2) |s_φ|² dt,
                  an upper bound on KL(q_φ(V_T) || N(0, I)). The paper uses
                  λ = 1, T = 1 and 8 steps; `ref_rate`, `horizon` and `steps` are
                  configurable; `learn_rate` learns λ per dimension (the bound holds
                  for any λ). With steps = 0 the bridge is its initial Gaussian.

All `sample` methods take a context of shape [S, c] and return v [S, dim] and the
per-sample KL term [S].
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


def mlp(d_in: int, d_out: int, hidden: int = 128, depth: int = 2, zero_last: bool = True,
        norm: bool = False) -> nn.Sequential:
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden)] + ([nn.LayerNorm(hidden)] if norm else []) + [nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    if zero_last:
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


def time_embedding(t: Tensor, dim: int = 32) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=t.dtype, device=t.device)
                      / max(half, 1))
    a = t[..., None] * freqs
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class BranchPosterior(nn.Module):
    def __init__(self, eta_dim: int, n_branches: int, hidden: int = 64):
        super().__init__()
        self.K = n_branches
        self.net = mlp(eta_dim, n_branches, hidden, zero_last=False)

    def probs(self, eta: Tensor) -> Tensor:
        return torch.softmax(self.net(eta), -1)

    def kl_uniform(self, rho: Tensor) -> Tensor:
        return (rho * torch.log(rho * self.K + 1e-30)).sum(-1)

    def gumbel(self, eta: Tensor, tau: float) -> Tensor:
        """Straight-through hard one-hot sample with Gumbel-softmax gradients."""
        logits = self.net(eta)
        u = torch.rand_like(logits).clamp(1e-10, 1 - 1e-10)
        soft = torch.softmax((logits - torch.log(-torch.log(u))) / tau, -1)
        hard = torch.zeros_like(soft).scatter_(-1, soft.argmax(-1, keepdim=True), 1.0)
        return hard + soft - soft.detach()


class GaussianPosterior(nn.Module):
    def __init__(self, dim: int, ctx_dim: int, rank: int = 0, hidden: int = 128):
        super().__init__()
        self.dim, self.rank = dim, rank
        self.net = mlp(ctx_dim, 2 * dim + dim * rank, hidden)    # zero init: starts at N(0, I)

    def params(self, ctx: Tensor):
        out = self.net(ctx)
        mu, logvar = out[:, :self.dim], out[:, self.dim:2 * self.dim].clamp(-8.0, 4.0)
        U = out[:, 2 * self.dim:].view(-1, self.dim, self.rank) if self.rank else None
        return mu, logvar, U

    def kl(self, mu: Tensor, logvar: Tensor, U: Tensor | None) -> Tensor:
        var = torch.exp(logvar)
        trace, logdet = var.sum(-1), logvar.sum(-1)
        if U is not None:
            trace = trace + (U ** 2).sum((-1, -2))
            small = torch.eye(self.rank, dtype=U.dtype, device=U.device) + \
                U.transpose(-1, -2) @ (U / var[..., None])
            logdet = logdet + torch.logdet(small)
        return 0.5 * (trace + (mu ** 2).sum(-1) - self.dim - logdet)

    def sample(self, ctx: Tensor) -> tuple[Tensor, Tensor]:
        mu, logvar, U = self.params(ctx)
        v = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        if U is not None:
            v = v + (U @ torch.randn(*U.shape[:-2], self.rank, 1, dtype=U.dtype,
                                     device=U.device)).squeeze(-1)
        return v, self.kl(mu, logvar, U)


class BridgePosterior(nn.Module):
    def __init__(self, dim: int, ctx_dim: int, steps: int = 8, horizon: float = 1.0,
                 ref_rate: float = 1.0, learn_rate: bool = False, hidden: int = 256,
                 t_embed: int = 32, ctx_embed: int = 64):
        super().__init__()
        self.dim, self.steps, self.T, self.t_embed = dim, steps, horizon, t_embed
        self.initial = GaussianPosterior(dim, ctx_dim)
        self.log_rate = nn.Parameter(torch.full((dim,), math.log(ref_rate)), requires_grad=learn_rate)
        self.ctx_net = mlp(ctx_dim, ctx_embed, ctx_embed, depth=1, zero_last=False)
        self.drift = mlp(dim + t_embed + ctx_embed, dim, hidden, norm=True)   # zero init

    def sample(self, ctx: Tensor) -> tuple[Tensor, Tensor]:
        v, kl = self.initial.sample(ctx)
        if self.steps == 0:
            return v, kl
        lam = torch.exp(self.log_rate)
        g2, dt = 2 * lam, self.T / self.steps
        decay = torch.exp(-lam * dt)
        coef = (1 - decay) / lam
        noise = torch.sqrt(1 - torch.exp(-2 * lam * dt))       # exact OU step variance, g² = 2λ
        ce = self.ctx_net(ctx)
        for i in range(self.steps):
            t = torch.full((len(v),), i / self.steps, dtype=v.dtype, device=v.device)
            s = self.drift(torch.cat([v, time_embedding(t, self.t_embed), ce], -1))
            kl = kl + 0.5 * (g2 * s ** 2).sum(-1) * dt
            v = decay * v + coef * g2 * s + noise * torch.randn_like(v)
        return v, kl

"""BRAID: branch-resolved amortised inference for multi-solution PDEs.

Generative model, for a normalised parameter η:

    b ~ Cat(U_K),  v ~ N(0, I),  h | v ~ SparseGP conditional at X = (η, b),
    w = w̄ + HyperNet(η, b, h) + B_b(η),   u(x) = SpectralDecoder(x; w).

B_b(η) is the branch bias: a per-branch offset of the decoder weights that breaks
the symmetry between branches (η-dependent by default, a constant matrix
optionally). It is part of every forward pass.

latent_coupling = 'hypernet' (as in the paper) feeds h to the hypernetwork, which
can learn to ignore it: the jointly learned decoder then absorbs the latent and the
field uncertainty collapses. latent_coupling = 'fixed' instead adds h through a
fixed random linear map, w = w̄ + H_θ(η, b) + B_b(η) + P h, so the latent always moves
the field and its posterior width is set by the physics (β).

Variational family: q(b, v | η) = q_ψ(b | η) q_φ(v | η, b), with q_φ either a
Gaussian or the diffusion bridge (see posteriors.py). The physics enters only
through the trainer's energy on the decoded fields.

The model is batched: every call takes S rows of (η, b) and returns S fields.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from .decoder import PeriodicChebyshevDecoder, SpectralDecoder
from .gp import SparseGP
from .posteriors import BranchPosterior, BridgePosterior, GaussianPosterior, mlp


class BranchBias(nn.Module):
    """B(η) ∈ R^{K × D_w}; the row selected by b is added to the decoder weights.

    Mode 'const' with `nodes` > 1 keeps one table per node of an even grid over η ∈ [0, 1]
    (scalar η) and interpolates linearly between them (constant outside): each node's rows can
    then hold a solve of the branches at that parameter (Gauss–Newton seeding at several η)."""

    def __init__(self, eta_dim: int, n_branches: int, n_weights: int, mode: str = 'eta',
                 init_scale: float = 0.05, antisymmetric: bool = False, hidden: int = 64,
                 nodes: int = 1):
        super().__init__()
        self.K, self.D, self.mode, self.n_nodes = n_branches, n_weights, mode, int(nodes)
        if mode == 'eta':
            self.net = mlp(eta_dim, n_branches * n_weights, hidden)    # zero at init
        elif mode == 'const':
            table = init_scale * torch.randn(n_branches, n_weights)
            if antisymmetric:              # initialised as B_1 = -B_0 (problems symmetric under u -> -u)
                table[1] = -table[0]
            if self.n_nodes > 1:
                if eta_dim != 1:
                    raise ValueError('bias nodes need a scalar parameter')
                table = table.expand(self.n_nodes, -1, -1).clone()
            self.table = nn.Parameter(table)
        else:
            raise ValueError(mode)

    def node_eta(self) -> Tensor:
        """η of the nodes, [n_nodes] (the single table of nodes = 1 sits at η = 1/2)."""
        if self.n_nodes == 1:
            return torch.full((1,), 0.5)
        return torch.linspace(0.0, 1.0, self.n_nodes)

    def rows(self, g: int = 0) -> Tensor:
        """The [K, D_w] table of node g (a view: writing to it sets that node)."""
        return self.table if self.n_nodes == 1 else self.table[g]

    def forward(self, eta: Tensor, b: Tensor) -> Tensor:
        """eta: [S, eta_dim], b: [S, K] -> [S, D_w]."""
        if self.mode == 'eta':
            return torch.einsum('sk,skd->sd', b, self.net(eta).view(-1, self.K, self.D))
        if self.n_nodes == 1:
            return b @ self.table
        t = eta[:, 0].clamp(0.0, 1.0) * (self.n_nodes - 1)
        i = t.floor().clamp(max=self.n_nodes - 2).long()
        a = (t - i)[:, None]
        rows = torch.einsum('sk,skd->sd', b, self.table[i]) * (1 - a)
        return rows + a * torch.einsum('sk,skd->sd', b, self.table[i + 1])


class BRAID(nn.Module):
    def __init__(self, eta_dim: int, n_branches: int, space_dim: int, field_dim: int = 1,
                 n_inducing: int = 32, channels: int = 16, decoder_hidden: tuple = (32,),
                 decoder_features: tuple = (256, 64, 64), decoder_lengthscale: float = 0.22,
                 posterior: dict | None = None, bias_mode: str = 'eta', bias_scale: float = 0.05,
                 bias_antisymmetric: bool = False, hyper_hidden: int = 128,
                 latent_coupling: str = 'hypernet', latent_scale: float = 1.0,
                 decoder_basis: tuple | None = None, decoder_decay: float = 1.0,
                 bias_nodes: int = 1):
        super().__init__()
        posterior = dict(posterior or {'kind': 'bridge'})
        self.eta_dim, self.K = eta_dim, n_branches
        self.branch = BranchPosterior(eta_dim, n_branches)
        self.gp = SparseGP(eta_dim, n_branches, n_inducing, channels)
        ctx = eta_dim + n_branches
        kind = posterior.pop('kind')
        if kind == 'bridge':
            self.latent = BridgePosterior(self.gp.latent_dim, ctx, **posterior)
        elif kind == 'gaussian':
            self.latent = GaussianPosterior(self.gp.latent_dim, ctx, **posterior)
        else:
            raise ValueError(kind)
        if decoder_basis is None:
            self.decoder = SpectralDecoder(space_dim, field_dim, decoder_hidden, decoder_features,
                                           decoder_lengthscale)
        else:                        # fixed Fourier x Chebyshev basis (periodic-box problems)
            self.decoder = PeriodicChebyshevDecoder(space_dim, field_dim, decoder_basis, decoder_decay)
        self.hyper = mlp(eta_dim + n_branches + channels, self.decoder.n_weights, hyper_hidden)
        self.bias = BranchBias(eta_dim, n_branches, self.decoder.n_weights, bias_mode, bias_scale,
                               bias_antisymmetric, nodes=bias_nodes)
        assert latent_coupling in ('hypernet', 'fixed')
        self.latent_coupling = latent_coupling
        if latent_coupling == 'fixed':
            D = self.decoder.n_weights
            P = torch.randn(channels, D) * latent_scale / (channels * D) ** 0.5
            self.register_buffer('latent_map', P)          # not trained

    # -- pieces ------------------------------------------------------------
    def weights(self, eta: Tensor, b: Tensor, sample_h: bool = True):
        """Decoder weights for rows (η, b): w [S, D_w], latent KL [S], hypernet offset [S, D_w]."""
        v, kl = self.latent.sample(torch.cat([eta, b], -1))
        mean, var = self.gp.conditional(v.view(len(v), self.gp.M, self.gp.channels), eta, b)
        h = mean + torch.sqrt(var)[:, None] * torch.randn_like(mean) if sample_h else mean
        if self.latent_coupling == 'fixed':
            delta = self.hyper(torch.cat([eta, b, torch.zeros_like(h)], -1))
            w = self.decoder.base_weights + delta + self.bias(eta, b) + h @ self.latent_map
        else:
            delta = self.hyper(torch.cat([eta, b, h], -1))
            w = self.decoder.base_weights + delta + self.bias(eta, b)
        return w, kl, delta

    def mean_weights(self, eta: Tensor, b: Tensor, n: int = 64) -> Tensor:
        """Posterior-mean decoder weights for rows (η, b): [S, D_w], averaged over n latent
        draws (`weights(sample_h=False)` still samples the latent v, so one call is one draw)."""
        w, _, _ = self.weights(eta.repeat_interleave(n, 0), b.repeat_interleave(n, 0), sample_h=False)
        return w.view(len(eta), n, -1).mean(1)

    def fields(self, eta: Tensor, b: Tensor, x: Tensor):
        """u [S, N, field_dim] at points x [S, N, d] (or [N, d], shared), and the latent KL [S]."""
        w, kl, delta = self.weights(eta, b)
        if x.dim() == 2:
            x = x.expand(len(w), *x.shape)
        return self.decoder(x, w), kl, delta

    def base_field(self, x: Tensor) -> Tensor:
        """The decoder with its base weights only, u(x; w̄): [N, field_dim]."""
        return self.decoder(x[None], self.decoder.base_weights[None])[0]

    @staticmethod
    def onehot(k: int | Tensor, K: int, n: int, like: Tensor) -> Tensor:
        b = torch.zeros(n, K, dtype=like.dtype, device=like.device)
        if isinstance(k, int):
            b[:, k] = 1.0
        else:
            b[torch.arange(n), k] = 1.0
        return b

    # -- prediction ----------------------------------------------------------
    @torch.no_grad()
    def predict(self, eta: Tensor, x: Tensor, n: int = 64, per_branch: bool = True):
        """Posterior samples at one parameter value η [eta_dim].

        per_branch=True draws n samples from every branch (for per-branch statistics);
        otherwise n samples from the mixture. Returns dict(u [*, N, f], branch [*], rho [K]).
        """
        eta = eta.reshape(1, -1)
        rho = self.branch.probs(eta)[0]
        if per_branch:
            ks = torch.arange(self.K, device=eta.device).repeat_interleave(n)
        else:
            ks = torch.multinomial(rho, n, replacement=True)
        b = self.onehot(ks, self.K, len(ks), eta)
        u, _, _ = self.fields(eta.expand(len(ks), -1), b, x)
        return dict(u=u, branch=ks, rho=rho)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def seed_everything(seed: int) -> None:
    import random

    import numpy as np
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (seeds any legacy numpy code a user calls)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


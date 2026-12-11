"""Spectral field decoder u(x; w).

A random-feature network whose weights w are an input, so each posterior sample
carries its own weights. One layer computes

    h_out = s ⊙ Φ(h_in)ᵀ W,    Φ(z) = sqrt(2 / D) cos(Ω z + c),

with learned frequencies Ω (initialised from a Matérn-5/2 spectral density),
phases c, per-output scales s, and weights W ∈ R^{d_out × D}. The decoder is a
single "skip" layer on x plus a deep correction path,

    u(x; w) = skip(x; w_0) + α · deep(x; w_1, ..., w_L),

where the deep path chains layers with tanh and LayerNorm, its last layer starts
at zero, and α = exp(log α) starts small. The full weight vector
w = (w_0, ..., w_L) ∈ R^{D_w} is split across the layers.

All forwards are batched over posterior samples: x has shape [S, N, d] and w
[S, D_w]; the output has shape [S, N, field_dim].
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


def matern52_frequencies(n: int, dim: int, lengthscale: float) -> Tensor:
    """Ω ~ multivariate Student-t (df = 5, scale 1 / l), the spectral density of Matérn-5/2."""
    z = torch.randn(n, dim)
    chi2 = torch.distributions.Chi2(df=5.0).sample((n,))
    return z / (lengthscale * torch.sqrt(chi2 / 5.0)[:, None])


class SpectralLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, n_features: int, lengthscale: float,
                 zero_init: bool = False):
        super().__init__()
        self.d_in, self.d_out, self.D = d_in, d_out, n_features
        self.freq = nn.Parameter(matern52_frequencies(n_features, d_in, lengthscale))   # [D, d_in]
        self.phase = nn.Parameter(torch.rand(n_features) * 2 * math.pi)                  # [D]
        self.log_scale = nn.Parameter(torch.zeros(d_out))
        w0 = torch.zeros(d_out, n_features) if zero_init else torch.randn(d_out, n_features)
        self.base = nn.Parameter(w0 / math.sqrt(n_features))                             # [d_out, D]

    @property
    def n_weights(self) -> int:
        return self.d_out * self.D

    def features(self, z: Tensor) -> Tensor:
        return math.sqrt(2.0 / self.D) * torch.cos(z @ self.freq.T + self.phase)    # [S, N, D]

    def forward(self, z: Tensor, W: Tensor) -> Tensor:
        """z: [S, N, d_in], W: [S, d_out, D] -> [S, N, d_out]."""
        return torch.einsum('snk,sok->sno', self.features(z), W) * torch.exp(self.log_scale)


class SpectralDecoder(nn.Module):
    def __init__(self, space_dim: int, field_dim: int = 1, hidden: tuple = (32,),
                 features: tuple = (256, 64, 64), lengthscale: float = 0.22):
        super().__init__()
        self.space_dim, self.field_dim = space_dim, field_dim
        self.skip = SpectralLayer(space_dim, field_dim, features[0], lengthscale)
        dims = [space_dim, *hidden, field_dim]
        deep_feats = list(features[1:]) or [features[0]]
        deep_feats += [deep_feats[-1]] * (len(dims) - 1 - len(deep_feats))
        self.deep = nn.ModuleList(
            SpectralLayer(dims[i], dims[i + 1], deep_feats[i], lengthscale,
                          zero_init=(i == len(dims) - 2))
            for i in range(len(dims) - 1))
        self.norms = nn.ModuleList(nn.LayerNorm(h) for h in hidden)
        self.log_alpha = nn.Parameter(torch.tensor(-2.0))
        self.layers = [self.skip, *self.deep]
        self.sizes = [layer.n_weights for layer in self.layers]

    @property
    def n_weights(self) -> int:
        return sum(self.sizes)

    @property
    def base_weights(self) -> Tensor:
        """The learned weight vector w̄ ∈ R^{D_w} (pretraining fits it)."""
        return torch.cat([layer.base.reshape(-1) for layer in self.layers])

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        """x: [S, N, space_dim], w: [S, D_w] (full weights, base included) -> [S, N, field_dim]."""
        parts = torch.split(w, self.sizes, dim=-1)
        Ws = [p.view(-1, layer.d_out, layer.D) for p, layer in zip(parts, self.layers, strict=True)]
        out = self.skip(x, Ws[0])
        h = x
        for i, layer in enumerate(self.deep):
            h_new = layer(h, Ws[i + 1])
            if i < len(self.deep) - 1:
                if h_new.shape[-1] == h.shape[-1]:
                    h_new = h_new + h
                h_new = torch.tanh(self.norms[i](h_new))
            h = h_new
        return out + torch.exp(self.log_alpha) * h


class ConstrainedDecoder(nn.Module):
    """A decoder whose outputs satisfy constraints exactly, by construction.

    encode(x) maps physical points to decoder inputs (e.g. (cos, sin) of a periodic
    coordinate: exact periodicity); assemble(raw, x) maps raw outputs to the physical
    fields using derivatives with respect to x (e.g. velocity as the curl of a potential:
    exact incompressibility; wall factors: exact boundary values). Gradients are taken
    with autograd, also under torch.no_grad() (outputs are then detached).
    """

    def __init__(self, inner: SpectralDecoder, encode, assemble):
        super().__init__()
        self.inner, self.encode, self.assemble = inner, encode, assemble
        self.linear = getattr(inner, 'linear', False)   # assemble is linear in raw (curl, factors)

    @property
    def n_weights(self) -> int:
        return self.inner.n_weights

    @property
    def base_weights(self) -> Tensor:
        return self.inner.base_weights

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        training = torch.is_grad_enabled()
        with torch.enable_grad():
            xg = x if x.requires_grad else x.detach().requires_grad_(True)
            out = self.assemble(self.inner(self.encode(xg), w), xg, create_graph=training)
        return out if training else out.detach()


class PeriodicChebyshevDecoder(nn.Module):
    """A fixed spectral basis u(x; w) = Σ_j w_j φ_j(x): Fourier harmonics in each periodic
    coordinate times Chebyshev polynomials in the last (bounded) one.

    It reads encoded inputs (cos θ_1, sin θ_1, ..., cos θ_p, sin θ_p, z) with z ∈ [0, 1], as
    produced by a problem's `encode`; harmonics cos nθ, sin nθ come from these by the angle
    recursion. Unlike random features, every derivative of every basis function is exact and
    of bounded size, so residuals of high-order PDEs can be driven down without derivative
    noise. Mode (n, m) is scaled by ((1 + n)(1 + m))^-decay, a smoothness preconditioner.
    """

    def __init__(self, space_dim: int, field_dim: int, modes: tuple, decay: float = 1.0):
        super().__init__()
        *n_per, n_z = (int(m) for m in modes)
        assert space_dim == 2 * len(n_per) + 1, 'expects (cos, sin) per periodic axis, then z'
        self.n_per, self.n_z, self.field_dim = n_per, n_z, field_dim
        orders = [torch.cat([torch.arange(n + 1), torch.arange(1, n + 1)]) for n in n_per]
        order = torch.zeros(1)
        for o in orders:
            order = (order[:, None] + o[None]).flatten()                 # total harmonic order
        order = (order[:, None] + 1) * (torch.arange(n_z + 1)[None] + 1)
        self.register_buffer('scale', order.flatten().pow(-decay))       # [n_basis]
        self.n_basis = len(self.scale)
        self.base = nn.Parameter(torch.zeros(field_dim, self.n_basis))
        self.linear = True                                # outputs are linear in the weights

    @property
    def n_weights(self) -> int:
        return self.field_dim * self.n_basis

    @property
    def base_weights(self) -> Tensor:
        return self.base.reshape(-1)

    @staticmethod
    def _harmonics(c: Tensor, s: Tensor, n: int) -> Tensor:
        """[1, cos θ .. cos nθ, sin θ .. sin nθ] from cos θ, sin θ: [..., 2n + 1]."""
        cs, sn = [torch.ones_like(c), c], [torch.zeros_like(s), s]
        for _ in range(n - 1):
            cn, sn_ = cs[-1], sn[-1]
            cs.append(cn * c - sn_ * s)                       # cos(k+1)θ
            sn.append(sn_ * c + cn * s)                       # sin(k+1)θ
        return torch.stack(cs[:n + 1] + sn[1:n + 1], -1)

    def features(self, x: Tensor) -> Tensor:
        phi = torch.ones_like(x[..., :1])
        for i, n in enumerate(self.n_per):
            h = self._harmonics(x[..., 2 * i], x[..., 2 * i + 1], n)
            phi = (phi[..., :, None] * h[..., None, :]).flatten(-2)
        t = 2 * x[..., -1] - 1
        T = [torch.ones_like(t), t]
        for _ in range(self.n_z - 1):
            T.append(2 * t * T[-1] - T[-2])
        cheb = torch.stack(T[:self.n_z + 1], -1)
        return (phi[..., :, None] * cheb[..., None, :]).flatten(-2) * self.scale

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        """x: [S, N, space_dim], w: [S, D_w] -> [S, N, field_dim]."""
        W = w.view(-1, self.field_dim, self.n_basis)
        return torch.einsum('snj,soj->sno', self.features(x), W)

"""Variational families for the two-dimensional toy, fitted by reverse KL.

Each family is a K-component mixture  q(b, z) = ρ_b q_b(z)  with a categorical
over components (exact expectation, K is small) and one of four
within-component laws:

  'diag'    q_b = N(μ_b, diag σ_b²)
  'full'    q_b = N(μ_b, L_b L_bᵀ)              (strongest Gaussian baseline)
  'bridge'  q_b = law at time T of the BRAID bridge: V_0 ~ N(μ_b, L_b L_bᵀ),
            dV = [-λ V + g² s_φ(V, t, b)] dt + g dW, OU reference with
            g² / (2λ) = 1, ETD-1 steps, Girsanov path KL. The paper uses
            T = 1; because the reference is stationary at N(0, I), the bound
            KL(q(V_T) || N(0, I)) <= path KL holds for any horizon T and any
            reference rate λ (with g = sqrt(2λ)). Design options studied here:
              ref_rate     λ of the reference (λ = 1 in the paper); small λ
                           injects less noise but makes transport costlier
              learn_rate   learn λ per dimension jointly (the bound stays valid)
              informed     add the target score ∇log p̃(v), scaled by a learned
                           function of time, to the drift (as in path-integral
                           and denoising-diffusion samplers)
  'flow'    q_b = the same Gaussian pushed through affine coupling layers: an
            expressive family with an exact density, used as a reference for
            what expressiveness alone can buy.

All are trained on BRAID's objective with the prior N(0, I) on z,

    F = KL(ρ || U_K) + Σ_b ρ_b ( E_{q_b}[β E(z)] + KL(q_b || N(0, I)) ),

where for the bridge KL(q_b || N(0, I)) is replaced by its path-space upper
bound KL(V_0) + E ∫ (g²/2) |s_φ|² dt, exactly as in the paper, and for the
flow it is estimated without bias from the exact log-density.

This is the KL on the joint (b, z) against p(z) U(b), whose slack over the
marginal KL(q(z) || p(z)) is log K − H_q(b | z): zero for duplicated components,
log K for distinct ones, so it favours duplicating the heaviest branch. With
`aux=True` the uniform U(b) is replaced by a learned branch classifier r_ω(b | z),

    F_aux = Σ_b ρ_b ( log ρ_b + E_{q_b}[β E(z) − log r_ω(b | z)] + KL(q_b || N(0, I)) ),

minimised jointly over q and ω (auxiliary variational inference). Its slack is
E_q KL(q(b | z) || r_ω(b | z)), which vanishes at the optimal classifier for
distinct and duplicated components alike, so distinct branches are no longer
penalised.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _time_embed(t: torch.Tensor, dim: int = 16) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=t.dtype) / half)
    a = t[..., None] * freqs
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


def _mlp(d_in: int, d_out: int, hidden: int) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(),
                        nn.Linear(hidden, hidden), nn.SiLU(),
                        nn.Linear(hidden, d_out)).double()
    nn.init.zeros_(net[-1].weight)      # start exactly at the Gaussian
    nn.init.zeros_(net[-1].bias)
    return net


class Mixture(nn.Module):
    def __init__(self, K: int, kind: str = 'full', init_means=None, init_std: float = 0.3,
                 steps: int = 8, horizon: float = 1.0, hidden: int = 128, d: int = 2,
                 n_coupling: int = 6, ref_rate: float = 1.0, learn_rate: bool = False,
                 informed: bool = False, aux: bool = False):
        super().__init__()
        assert kind in ('diag', 'full', 'bridge', 'flow')
        self.K, self.kind, self.d, self.steps, self.T = K, kind, d, steps, horizon
        mu = torch.zeros(K, d) if init_means is None else torch.as_tensor(init_means)
        self.mu = nn.Parameter(mu.clone().double())
        self.logits = nn.Parameter(torch.zeros(K, dtype=torch.float64))
        self.log_sd = nn.Parameter(torch.full((K, d), math.log(init_std), dtype=torch.float64))
        self.offdiag = nn.Parameter(torch.zeros(K, d * (d - 1) // 2, dtype=torch.float64),
                                    requires_grad=kind != 'diag')
        if kind == 'bridge':
            self.log_rate = nn.Parameter(torch.full((d,), math.log(ref_rate), dtype=torch.float64),
                                         requires_grad=learn_rate)
            self.drift = _mlp(d + 16 + K, d, hidden)
            self.informed = informed
            if informed:
                self.score_gain = _mlp(16 + K, d, 32)   # zero at init: starts at the reference
        self.score_fn = None   # set by free_energy for score-informed drifts
        self.classifier = _mlp(d, K, 64) if aux and K > 1 else None
        if kind == 'flow':
            self.couplings = nn.ModuleList([_mlp(1 + K, 2, hidden) for _ in range(n_coupling)])

    # -- pieces ------------------------------------------------------------
    def rho(self) -> torch.Tensor:
        return torch.softmax(self.logits, 0)

    def chol(self, k: int) -> torch.Tensor:
        L = torch.diag(torch.exp(self.log_sd[k]))
        i, j = torch.tril_indices(self.d, self.d, -1)
        return L.index_put((i, j), self.offdiag[k])

    def _gauss_kl(self, k: int) -> torch.Tensor:
        """KL(N(μ_k, L Lᵀ) || N(0, I)), closed form."""
        L = self.chol(k)
        return 0.5 * ((L ** 2).sum() + (self.mu[k] ** 2).sum() - self.d
                      - 2 * torch.log(torch.diagonal(L)).sum())

    def _onehot(self, k: int, n: int) -> torch.Tensor:
        b = torch.zeros(n, self.K, dtype=torch.float64)
        b[:, k] = 1.0
        return b

    def sample(self, k: int, n: int):
        """n reparameterised samples of component k and per-sample KL(q_k || N(0, I)) terms."""
        eps = torch.randn(n, self.d, dtype=torch.float64)
        z = self.mu[k] + eps @ self.chol(k).T
        if self.kind in ('diag', 'full'):
            return z, self._gauss_kl(k).expand(n)
        if self.kind == 'flow':
            return self._flow(k, z, eps)
        return self._bridge(k, z)

    def _bridge(self, k: int, z: torch.Tensor):
        """ETD-1 rollout of dV = [-λV + g² s] dt + g dW with g² = 2λ (stationary N(0, I))."""
        n = len(z)
        dt = self.T / self.steps
        lam = torch.exp(self.log_rate)
        g2 = 2 * lam
        decay = torch.exp(-lam * dt)
        coef = (1.0 - decay) / lam
        noise = torch.sqrt(1.0 - torch.exp(-2 * lam * dt))      # g² (1 - e^{-2λdt}) / (2λ)
        onehot = self._onehot(k, n)
        kl = self._gauss_kl(k).expand(n)
        for i in range(self.steps):
            t = torch.full((n,), i / self.steps, dtype=torch.float64)
            te = _time_embed(t)
            s = self.drift(torch.cat([z, te, onehot], -1))
            if self.informed and self.score_fn is not None:
                s = s + self.score_gain(torch.cat([te, onehot], -1)) * self.score_fn(z)
            kl = kl + 0.5 * (g2 * s ** 2).sum(-1) * dt
            z = decay * z + coef * g2 * s + noise * torch.randn_like(z)
        return z, kl

    def _flow(self, k: int, z: torch.Tensor, eps: torch.Tensor):
        """Affine couplings on top of the Gaussian, tracking the exact log-density."""
        logq = (-0.5 * (eps ** 2).sum(-1) - 0.5 * self.d * math.log(2 * math.pi)
                - torch.log(torch.diagonal(self.chol(k))).sum())
        onehot = self._onehot(k, len(z))
        for i, net in enumerate(self.couplings):
            a, b = (0, 1) if i % 2 == 0 else (1, 0)
            out = net(torch.cat([z[:, a:a + 1], onehot], -1))
            s = 2.0 * torch.tanh(out[:, 0] / 2.0)
            zb = z[:, b] * torch.exp(s) + out[:, 1]
            z = torch.stack([z[:, 0], zb] if b == 1 else [zb, z[:, 1]], -1)
            logq = logq - s
        lognorm = -0.5 * (z ** 2).sum(-1) - 0.5 * self.d * math.log(2 * math.pi)
        return z, logq - lognorm

    # -- objective ---------------------------------------------------------
    def free_energy(self, energy, beta: float, n: int = 512, ent_weight: float = 0.0):
        """F (a Monte Carlo estimate) and the per-component terms L_b."""
        rho = self.rho()
        if self.kind == 'bridge' and self.informed:
            def score(z):
                train = torch.is_grad_enabled()          # read before enable_grad below
                with torch.enable_grad():
                    zz = z if z.requires_grad else z.detach().requires_grad_(True)
                    lp = (-0.5 * (zz ** 2).sum(-1) - beta * energy(zz)).sum()
                    gr, = torch.autograd.grad(lp, zz, create_graph=train)
                # clip the score so far-out samples cannot produce huge drifts
                return gr.clamp(-50.0, 50.0)
            self.score_fn = score
        L = []
        for k in range(self.K):
            z, kl = self.sample(k, n)
            label = (-torch.log_softmax(self.classifier(z), -1)[:, k] if self.classifier is not None
                     else torch.full_like(kl, math.log(self.K)))      # −log r(b | z), uniform: log K
            L.append((beta * energy(z) + kl + label).mean())
        L = torch.stack(L)
        kl_cat = (rho * torch.log(rho + 1e-30)).sum()
        ent = -(rho * torch.log(rho + 1e-30)).sum()
        return kl_cat + (rho * L).sum() - ent_weight * ent, L.detach()

    @torch.no_grad()
    def draw(self, n: int):
        """Samples from the mixture q(z) and their component labels."""
        counts = torch.distributions.Multinomial(n, self.rho()).sample().long()
        zs, bs = [], []
        for k in range(self.K):
            if counts[k] > 0:
                z, _ = self.sample(k, int(counts[k]))
                zs.append(z)
                bs.append(torch.full((int(counts[k]),), k))
        return torch.cat(zs), torch.cat(bs)


def fit(model: Mixture, energy, beta: float, iters: int = 4000, lr: float = 5e-3, n: int = 512,
        anneal: float = 0.4, beta0: float = 1e-2, ent_weight: float = 0.0,
        ent_floor: float = 0.0, ent_span: float = 0.5, clip: float = 10.0,
        log_every: int = 0, callback=None):
    """Adam on F with cosine learning-rate decay, a geometric temperature ramp from
    β·beta0 to β over the first `anneal` fraction of training (identical for every
    family), and an optional entropy bonus decaying to a floor."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    hist = []
    for it in range(iters):
        frac = it / iters
        b = beta * beta0 ** max(0.0, 1 - frac / anneal) if anneal > 0 else beta
        w = (ent_floor + (ent_weight - ent_floor) * max(0.0, 1 - frac / ent_span)
             if ent_weight else 0.0)
        F, _ = model.free_energy(energy, b, n, ent_weight=w)
        opt.zero_grad()
        F.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        sched.step()
        if log_every and it % log_every == 0:
            hist.append(dict(it=it, F=float(F), beta=b, rho=model.rho().detach().numpy().copy(),
                             mu=model.mu.detach().numpy().copy()))
            if callback is not None:
                callback(it, model)
    return hist


def energy_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    """Energy distance 2E|X-Y| - E|X-X'| - E|Y-Y'| (unbiased within-sample terms)."""
    def mean_d(a, b, same):
        d = torch.cdist(a, b)
        if same:
            n = a.shape[0]
            return float(d.sum() / (n * (n - 1)))
        return float(d.mean())
    return 2 * mean_d(x, y, False) - mean_d(x, x, True) - mean_d(y, y, True)


def spread(y: torch.Tensor) -> float:
    """E|Y - Y'|, the scale used to make energy distances comparable across temperatures."""
    d = torch.cdist(y, y)
    n = len(y)
    return float(d.sum() / (n * (n - 1)))

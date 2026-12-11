"""Exactness checks for the two-dimensional theory lab."""
import math

import numpy as np
import torch

from braid.toy.bratu_manifold import BratuManifold, Grid, branch_thetas, fold
from braid.toy.families import Mixture


def test_fold_location():
    lam_c, theta_c = fold()
    assert abs(lam_c - 3.513830719) < 1e-6
    assert abs(theta_c - 4.798714561) < 1e-6
    assert branch_thetas(lam_c + 0.01) == []


def test_branches_are_exact_zeros_of_the_energy():
    for lam in (0.5, 2.0, 3.4):
        m = BratuManifold(lam=lam)
        assert torch.all(m.energy(m.minima()) < 1e-20)


def test_field_satisfies_boundary_conditions():
    m = BratuManifold(lam=2.0)
    z = torch.randn(16, 2, dtype=torch.float64)
    ends = m.field(z, torch.tensor([0.0, 1.0], dtype=torch.float64))
    assert torch.allclose(ends, torch.zeros_like(ends), atol=1e-12)


def test_branch_weights_converge_to_the_laplace_limit():
    """Theorem 4.3: ρ_β → ρ* ∝ Π(z_k) det(H_k)^{-1/2} as β → ∞."""
    m = BratuManifold(lam=3.0)
    g = Grid(m, n=301)
    rho_star = m.laplace_weights()
    err = [np.abs(g.exact(b)['rho'] - rho_star).max() for b in (10.0, 1e3, 1e5)]
    assert err[0] > err[1] > err[2] and err[2] < 1e-3


def test_exact_integrals_agree_with_the_coarse_grid_at_high_temperature():
    g = Grid(BratuManifold(lam=2.0), n=301)
    assert abs(g.exact(1.0)['log_Z'] - g.log_Z(1.0)) < 1e-2


def test_gaussian_kl_matches_monte_carlo():
    q = Mixture(1, 'full', init_means=[[0.4, -0.2]])
    with torch.no_grad():
        q.offdiag.fill_(0.3)
        z, kl = q.sample(0, 200000)
        L = q.chol(0)
        cov = L @ L.T
        logq = torch.distributions.MultivariateNormal(q.mu[0], cov).log_prob(z)
        logp = -0.5 * (z ** 2).sum(-1) - math.log(2 * math.pi)
    assert abs(float((logq - logp).mean()) - float(kl[0])) < 1e-2


def test_flow_log_density_matches_the_jacobian():
    """log q(z) tracked by the couplings equals log N(ε) - log|det dz/dε|."""
    torch.manual_seed(0)
    q = Mixture(1, 'flow', init_means=[[0.3, -0.1]], init_std=0.7)
    with torch.no_grad():
        q.offdiag.fill_(0.2)
        for net in q.couplings:
            net[-1].weight.normal_(0, 0.5)
            net[-1].bias.normal_(0, 0.2)

    def push(e):
        z0 = q.mu[0] + e @ q.chol(0).T
        return q._flow(0, z0[None], e[None])[0][0]

    for _ in range(5):
        e = torch.randn(2, dtype=torch.float64)
        J = torch.autograd.functional.jacobian(push, e)
        z0 = q.mu[0] + e @ q.chol(0).T
        z, kl = q._flow(0, z0[None], e[None])
        logq = kl[0] + (-0.5 * (z[0] ** 2).sum() - math.log(2 * math.pi))
        expected = -0.5 * (e ** 2).sum() - math.log(2 * math.pi) - torch.log(torch.det(J).abs())
        assert abs(float(logq - expected)) < 1e-9

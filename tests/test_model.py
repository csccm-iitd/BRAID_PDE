"""Unit tests for the model core and the physics helpers."""
import math

import torch

from braid.model.braid import BRAID
from braid.model.decoder import SpectralDecoder
from braid.model.gp import SparseGP
from braid.model.posteriors import BridgePosterior, GaussianPosterior
from braid.physics.base import grad, laplacian
from braid.physics.bratu import Bratu1D, bratu1d_exact

torch.set_default_dtype(torch.float64)


def test_whitened_conditional_matches_the_standard_svgp_formula():
    torch.manual_seed(0)
    gp = SparseGP(eta_dim=1, n_branches=2, n_inducing=12, channels=3).double()
    v = torch.randn(5, 12, 3)
    eta, b = torch.rand(5, 1), torch.eye(2)[torch.tensor([0, 1, 0, 1, 1])]
    mean, var = gp.conditional(v, eta, b)
    Kzz = gp.kernel(gp.Z_eta, gp.Z_b, gp.Z_eta, gp.Z_b) + gp.jitter * torch.eye(12)
    L = torch.linalg.cholesky(Kzz)
    a = torch.einsum('mn,snc->smc', L, v)                         # inducing values a = L v
    kxz = gp.kernel(eta, b, gp.Z_eta, gp.Z_b)
    mean_ref = torch.einsum('sm,smc->sc', kxz @ torch.linalg.inv(Kzz), a)
    kxx = torch.diagonal(gp.kernel(eta, b, eta, b))
    var_ref = kxx - torch.einsum('sm,mn,sn->s', kxz, torch.linalg.inv(Kzz), kxz)
    assert torch.allclose(mean, mean_ref, atol=1e-8)
    assert torch.allclose(var, var_ref.clamp(min=1e-8), atol=1e-8)


def test_gaussian_kl_matches_monte_carlo_with_low_rank():
    torch.manual_seed(0)
    q = GaussianPosterior(dim=4, ctx_dim=3, rank=2).double()
    with torch.no_grad():
        q.net[-1].bias.normal_(0, 0.4)
    ctx = torch.zeros(1, 3)
    mu, logvar, U = q.params(ctx)
    cov = torch.diag(torch.exp(logvar[0])) + U[0] @ U[0].T
    qd = torch.distributions.MultivariateNormal(mu[0], cov)
    pd = torch.distributions.MultivariateNormal(torch.zeros(4), torch.eye(4))
    assert torch.allclose(q.kl(mu, logvar, U)[0], torch.distributions.kl_divergence(qd, pd), atol=1e-8)
    v, _ = q.sample(ctx.expand(200000, -1))
    assert torch.allclose(v.T.cov(), cov, atol=2e-2)


def test_bridge_at_initialisation_is_the_reference_process():
    """Zero drift: no path KL, and N(0, I) stays N(0, I) through the OU steps."""
    torch.manual_seed(0)
    br = BridgePosterior(dim=3, ctx_dim=2, steps=8).double()
    v, kl = br.sample(torch.zeros(200000, 2))
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-12)
    assert torch.allclose(v.mean(0), torch.zeros(3), atol=1e-2)
    assert torch.allclose(v.T.cov(), torch.eye(3), atol=2e-2)


def test_batched_decoder_equals_per_sample_evaluation():
    torch.manual_seed(0)
    dec = SpectralDecoder(space_dim=2, field_dim=3, hidden=(16,), features=(32, 16, 16)).double()
    x = torch.rand(4, 10, 2)
    w = dec.base_weights[None] + 0.1 * torch.randn(4, dec.n_weights)
    batched = dec(x, w)
    single = torch.stack([dec(x[i:i + 1], w[i:i + 1])[0] for i in range(4)])
    assert torch.allclose(batched, single, atol=1e-12)


def test_branch_bias_separates_branches_and_starts_at_zero():
    torch.manual_seed(0)
    m = BRAID(eta_dim=1, n_branches=2, space_dim=1, decoder_features=(32, 16), n_inducing=8,
              channels=4).double()
    eta = torch.zeros(2, 1)
    assert torch.allclose(m.bias(eta, torch.eye(2)), torch.zeros(2, m.decoder.n_weights))
    with torch.no_grad():
        m.bias.net[-1].bias.normal_()
    out = m.bias(eta, torch.eye(2))
    assert not torch.allclose(out[0], out[1])


def test_derivative_helpers_match_closed_forms():
    x = torch.rand(3, 20, 2, requires_grad=True)
    u = torch.sin(x[..., 0]) * torch.exp(x[..., 1])
    g = grad(u, x)
    assert torch.allclose(g[..., 0], torch.cos(x[..., 0]) * torch.exp(x[..., 1]))
    assert torch.allclose(laplacian(u, x), torch.zeros_like(u), atol=1e-12)   # harmonic


def test_bratu_residual_vanishes_on_both_exact_branches():
    prob = Bratu1D()
    x_int, x_bnd = prob.collocation()
    for lam in (1.5, 2.5, 3.0):
        for branch in ('lower', 'upper'):
            xi = x_int.double()[None].clone().requires_grad_(True)
            u = bratu1d_exact(lam, branch, xi[0])[None]
            R = prob.residual(u, xi, torch.tensor([lam]))
            assert R.abs().max() < 1e-9
            assert bratu1d_exact(lam, branch, x_bnd.double()).abs().max() < 1e-12


def test_bratu_upper_amplitude_matches_the_known_value():
    x = torch.tensor([[0.5]], dtype=torch.float64)
    assert abs(float(bratu1d_exact(2.0, 'upper', x)) - 2.0 * math.log(math.cosh(8.507 / 4))) < 1e-2


def test_seeding_keeps_fixed_parameters_fixed():
    """seed_branches must restore every parameter's trainable flag (the bridge's
    reference rate is fixed unless learn_rate=True)."""
    from braid.train.stages import seed_branches
    torch.set_default_dtype(torch.float32)
    m = BRAID(eta_dim=1, n_branches=2, space_dim=1, decoder_features=(32, 16), n_inducing=8,
              channels=4, posterior={'kind': 'bridge', 'steps': 2})
    assert not m.latent.log_rate.requires_grad
    seed_branches(m, Bratu1D(), steps=2)
    assert not m.latent.log_rate.requires_grad
    torch.set_default_dtype(torch.float64)


def test_matern52_frequencies_reproduce_the_kernel():
    """Bochner: E[cos(ω r)] over the sampled frequencies equals the Matérn-5/2 kernel."""
    from braid.model.decoder import matern52_frequencies
    torch.manual_seed(0)
    ell = 0.5
    w = matern52_frequencies(400000, 1, ell).double()[:, 0]
    for r in (0.1, 0.25, 0.6):
        s = math.sqrt(5.0) * r / ell
        k = (1 + s + s ** 2 / 3) * math.exp(-s)
        assert abs(float(torch.cos(w * r).mean()) - k) < 5e-3


def test_evaluation_uses_each_problems_default_grid():
    from braid.physics.bratu import Bratu2D
    assert Bratu2D().evaluation_points().shape == (41 * 41, 2)


def test_rb_seeds_are_divergence_free_roll_modes():
    from braid.physics.rayleigh_benard import RayleighBenard2D
    prob = RayleighBenard2D()
    x = torch.rand(200, 2) * torch.tensor([4.0, 1.0])
    for seed in prob.seeds(5000.0):
        xr = x[None].clone().requires_grad_(True)
        u = seed(xr[0])[None]
        div = grad(u[..., 0], xr)[..., 0] + grad(u[..., 1], xr)[..., 1]
        assert div.abs().max() < 1e-8
        assert abs(float(u[0, :, :2].abs().max()) - 15.0) < 1.0   # generic amplitude


def test_mean_weights_average_the_latent_draws():
    torch.manual_seed(0)
    m = BRAID(eta_dim=1, n_branches=2, space_dim=1, decoder_features=(32, 16), n_inducing=8,
              channels=4).double()
    eta, b = torch.zeros(2, 1, dtype=torch.float64), torch.eye(2, dtype=torch.float64)
    with torch.no_grad():
        for q in m.parameters():                        # at initialisation w ignores v
            q.add_(0.1 * torch.randn_like(q))
        w = m.mean_weights(eta, b, n=4096)
        draws = torch.stack([m.weights(eta, b, sample_h=False)[0] for _ in range(64)])
    sd = draws.std(0)
    assert w.shape == draws.shape[1:]
    assert sd.max() > 0                                 # one call is one random draw
    assert ((w - draws.mean(0)).abs() <= 5 * sd / 64 ** 0.5 + 1e-12).all()


def test_bias_nodes_interpolate_linearly_between_node_tables():
    from braid.model.braid import BranchBias
    one = BranchBias(1, 2, 5, mode='const', nodes=1)
    b = torch.eye(2)
    assert torch.equal(one(torch.rand(2, 1), b), one.table)        # one node: η-independent
    bias = BranchBias(1, 2, 5, mode='const', nodes=3)
    with torch.no_grad():
        bias.table.copy_(torch.randn(3, 2, 5))
    T = bias.table.detach()
    at = lambda e, k: bias(torch.full((1, 1), e), b[k:k + 1])[0].detach()   # noqa: E731
    for g, e in enumerate(bias.node_eta().tolist()):
        for k in range(2):
            assert torch.allclose(at(e, k), T[g, k])
            assert torch.allclose(bias.rows(g)[k], T[g, k])
    assert torch.allclose(at(0.25, 1), 0.5 * (T[0, 1] + T[1, 1]))
    assert torch.allclose(at(0.9, 0), 0.2 * T[1, 0] + 0.8 * T[2, 0])
    assert torch.allclose(at(-0.3, 0), T[0, 0]) and torch.allclose(at(1.4, 1), T[2, 1])
    soft = torch.tensor([[0.3, 0.7]])                                     # soft branch weights
    assert torch.allclose(bias(torch.full((1, 1), 0.25), soft)[0],
                          0.3 * at(0.25, 0) + 0.7 * at(0.25, 1))

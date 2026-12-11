"""Laplace posterior on problems whose Gaussian posterior is known in closed form."""
import math

import pytest
import torch

from braid.evaluate.laplace import gauss_newton_matrix, jacobian, laplace_covariance, laplace_std


@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def problem(m=50, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, n, generator=g), torch.randn(m, generator=g)


def test_jacobian_of_a_linear_residual_is_the_matrix():
    A, b = problem()
    J = jacobian(lambda w: A @ w - b, torch.zeros(A.shape[1]), chunk=3)   # chunks not dividing n
    assert torch.allclose(J, A, atol=1e-12)


def test_jacobian_through_spatial_autograd_matches_finite_differences():
    x = torch.linspace(0.1, 0.9, 30)
    K = 5

    def residual(w):
        xx = x.clone().requires_grad_(True)
        u = (w * torch.sin(xx[:, None] * torch.arange(1, K + 1) * math.pi)).sum(-1)
        du, = torch.autograd.grad(u.sum(), xx, create_graph=True)
        return du + u ** 2                      # nonlinear in w, differentiates in x
    w = torch.randn(K, generator=torch.Generator().manual_seed(1))
    J = jacobian(residual, w)
    eps = 1e-6
    fd = torch.stack([(residual(w + eps * e).detach() - residual(w - eps * e).detach()) / (2 * eps)
                      for e in torch.eye(K)], 1)
    assert torch.allclose(J, fd, atol=1e-7)


def test_covariance_is_the_bayesian_linear_regression_posterior():
    # exp(-β/2 |Aw - b|² - α/2 |w|²) is Gaussian with covariance (β AᵀA + α I)⁻¹
    A, b = problem()
    H = gauss_newton_matrix(lambda w: A @ w - b, torch.zeros(A.shape[1]))
    beta, alpha = 3.0, 0.5
    S = laplace_covariance(H, beta, alpha)
    assert torch.allclose(S, torch.linalg.inv(beta * A.T @ A + alpha * torch.eye(A.shape[1])), atol=1e-10)


def test_field_std_is_the_marginal_std_of_samples():
    A, _ = problem()
    H = A.T @ A
    G = torch.randn(20, A.shape[1], generator=torch.Generator().manual_seed(2))
    sd = laplace_std(G, H, beta=2.0, alpha=0.1)
    S = laplace_covariance(H, 2.0, 0.1)
    z = torch.distributions.MultivariateNormal(torch.zeros(len(S)), S).sample((200000,))
    assert torch.allclose(sd, (z @ G.T).std(0), rtol=1e-2)


def test_symmetry_directions_carry_no_variance_and_the_rest_is_the_restricted_posterior():
    # a residual blind to one direction t (like a translation mode): H t = 0
    A, b = problem()
    t = torch.randn(A.shape[1], generator=torch.Generator().manual_seed(3))
    t = t / t.norm()
    P = torch.eye(len(t)) - torch.outer(t, t)
    A0 = A @ P
    H = A0.T @ A0
    S = laplace_covariance(H, beta=1.0, null=[t])
    assert torch.isfinite(S).all()
    assert torch.allclose(S @ t, torch.zeros_like(t), atol=1e-10)
    # on the complement: the pseudo-inverse of the restricted Hessian
    assert torch.allclose(S, torch.linalg.pinv(H, hermitian=True, rtol=1e-10), atol=1e-8)


def test_temperature_scales_the_std_as_one_over_sqrt_beta():
    A, _ = problem()
    G = torch.randn(10, A.shape[1], generator=torch.Generator().manual_seed(4))
    s1, s4 = (laplace_std(G, A.T @ A, beta) for beta in (1.0, 4.0))
    assert torch.allclose(s1, 2 * s4, rtol=1e-10)


def test_zero_or_repeated_null_vectors_remove_no_extra_direction():
    A, _ = problem()
    H = A.T @ A
    t = torch.randn(A.shape[1], generator=torch.Generator().manual_seed(4))
    S1 = laplace_covariance(H, 1.0, 0.1, null=[t])
    assert torch.allclose(laplace_covariance(H, 1.0, 0.1, null=[t, 2 * t, torch.zeros_like(t)]), S1, atol=1e-10)
    assert torch.allclose(laplace_covariance(H, 1.0, 0.1, null=[torch.zeros_like(t)]),
                          laplace_covariance(H, 1.0, 0.1), atol=1e-10)


def test_a_prior_keeps_weakly_determined_directions_instead_of_truncating_them():
    # curvature 1 and 0 with a tiny prior: the flat direction has variance 1/α, not 0
    H = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    S = laplace_covariance(H, beta=1.0, alpha=1e-14)
    assert torch.allclose(S, torch.diag(torch.tensor([1 / (1 + 1e-14), 1e14], dtype=torch.float64)))

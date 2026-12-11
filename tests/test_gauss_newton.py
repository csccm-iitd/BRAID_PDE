"""Levenberg–Marquardt solver on problems with known answers."""
import math

import pytest
import torch

from braid.train.gauss_newton import gauss_newton


@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def linear_problem(seed=0, m=60, n=12):
    g = torch.Generator().manual_seed(seed)
    A, b = torch.randn(m, n, generator=g), torch.randn(m, generator=g)
    return A, b, torch.linalg.lstsq(A, b[:, None]).solution[:, 0]


def test_linear_least_squares_reaches_the_lstsq_solution():
    A, b, w_star = linear_problem()
    w = torch.zeros(A.shape[1])
    gauss_newton(lambda v: A @ v - b, w, steps=10)
    assert torch.allclose(w, w_star, atol=1e-8)


def test_rosenbrock_converges_to_the_minimum():
    w = torch.tensor([-1.2, 1.0])
    gauss_newton(lambda v: torch.stack([10 * (v[1] - v[0] ** 2), 1 - v[0]]), w, steps=100)
    assert torch.allclose(w, torch.tensor([1.0, 1.0]), atol=1e-8)


def test_accepted_steps_strictly_lower_the_loss():
    w = torch.tensor([-1.2, 1.0])
    hist = gauss_newton(lambda v: torch.stack([10 * (v[1] - v[0] ** 2), 1 - v[0]]), w, steps=100)
    assert all(h['new_loss'] < h['loss'] for h in hist if h['accepted'])
    assert all(a['new_loss'] == b['loss'] for a, b in zip(hist[:-1], hist[1:], strict=True))


def test_mask_freezes_weights_and_solves_the_restricted_problem():
    A, b, _ = linear_problem()
    mask = torch.zeros(A.shape[1])
    mask[::2] = 1
    w = torch.randn(A.shape[1], generator=torch.Generator().manual_seed(1))
    frozen = w[1::2].clone()
    gauss_newton(lambda v: A @ v - b, w, steps=10, mask=mask)
    assert torch.equal(w[1::2], frozen)
    # optimal over the free weights, the frozen ones held fixed
    sub = torch.linalg.lstsq(A[:, ::2], (b - A[:, 1::2] @ frozen)[:, None]).solution[:, 0]
    assert torch.allclose(w[::2], sub, atol=1e-8)


def test_damping_stays_bounded_and_stops_at_a_minimum():
    A, b, w_star = linear_problem()
    w = w_star.clone()
    hist = gauss_newton(lambda v: A @ v - b, w, steps=50, max_damping=1e3)
    assert len(hist) < 50                       # stopped early: nothing lowers the loss
    assert all(h['damping'] <= 1e3 for h in hist)
    assert torch.allclose(w, w_star, atol=1e-10)


def test_a_full_solve_after_a_converged_masked_solve_still_converges():
    # regression: the damping a converged first phase drives up must not freeze the second
    A, b, w_star = linear_problem()
    mask = torch.zeros(A.shape[1])
    mask[:4] = 1
    w = torch.zeros(A.shape[1])
    gauss_newton(lambda v: A @ v - b, w, steps=30, mask=mask)
    gauss_newton(lambda v: A @ v - b, w, steps=10)
    assert torch.allclose(w, w_star, atol=1e-8)


def test_residual_with_spatial_autograd_like_a_pde():
    # -u'' + u^3 = f on (0, 1), u = sum_k w_k sin(k pi x): the residual differentiates in x
    K = 6
    w_true = torch.tensor([1.0, 0.3, 0.0, -0.1, 0.0, 0.0])
    x = torch.linspace(0.02, 0.98, 80)

    def field(w, x):
        k = torch.arange(1, K + 1) * math.pi
        return (w * torch.sin(x[:, None] * k)).sum(-1)

    def residual(w):
        xx = x.clone().requires_grad_(True)
        u = field(w, xx)
        du, = torch.autograd.grad(u.sum(), xx, create_graph=True)
        d2u, = torch.autograd.grad(du.sum(), xx, create_graph=True)
        return -d2u + u ** 3 - f
    with torch.no_grad():
        k = torch.arange(1, K + 1) * math.pi
        f = (w_true * k ** 2 * torch.sin(x[:, None] * k)).sum(-1) + field(w_true, x) ** 3
    w = w_true + 0.2 * torch.randn(K, generator=torch.Generator().manual_seed(2))
    gauss_newton(residual, w, steps=30)
    assert torch.allclose(w, w_true, atol=1e-8)


# -- block (explicit-Jacobian) variant: same answers, residual split into chunks ----------
from braid.train.gauss_newton import gauss_newton_blocks  # noqa: E402


def blocks_of(A, b, sizes=(17, 25, 18)):
    out, i = [], 0
    for s in sizes:
        Ai, bi = A[i:i + s], b[i:i + s]
        out.append(lambda v, Ai=Ai, bi=bi: Ai @ v - bi)
        i += s
    return out


def test_blocks_reach_the_lstsq_solution():
    A, b, w_star = linear_problem()
    w = torch.zeros(A.shape[1])
    gauss_newton_blocks(blocks_of(A, b), w, steps=10, batch=5)       # batch not dividing n
    assert torch.allclose(w, w_star, atol=1e-8)


def test_blocks_rosenbrock_matches_the_cg_solver():
    rb = [lambda v: (10 * (v[1] - v[0] ** 2))[None], lambda v: (1 - v[0])[None]]
    w = torch.tensor([-1.2, 1.0])
    hist = gauss_newton_blocks(rb, w, steps=100)
    assert torch.allclose(w, torch.tensor([1.0, 1.0]), atol=1e-8)
    assert all(h['new_loss'] < h['loss'] for h in hist if h['accepted'])


def test_blocks_mask_freezes_weights_and_solves_the_restricted_problem():
    A, b, _ = linear_problem()
    mask = torch.zeros(A.shape[1])
    mask[::2] = 1
    w = torch.randn(A.shape[1], generator=torch.Generator().manual_seed(1))
    frozen = w[1::2].clone()
    gauss_newton_blocks(blocks_of(A, b), w, steps=10, mask=mask)
    assert torch.equal(w[1::2], frozen)
    sub = torch.linalg.lstsq(A[:, ::2], (b - A[:, 1::2] @ frozen)[:, None]).solution[:, 0]
    assert torch.allclose(w[::2], sub, atol=1e-8)


def test_blocks_pde_residual_split_over_points_equals_the_unsplit_solve():
    K = 6
    w_true = torch.tensor([1.0, 0.3, 0.0, -0.1, 0.0, 0.0])
    x = torch.linspace(0.02, 0.98, 80)
    k = torch.arange(1, K + 1) * math.pi

    def residual_on(xs):
        with torch.no_grad():
            f = (w_true * k ** 2 * torch.sin(xs[:, None] * k)).sum(-1) + \
                (w_true * torch.sin(xs[:, None] * k)).sum(-1) ** 3

        def r(w):
            xx = xs.clone().requires_grad_(True)
            u = (w * torch.sin(xx[:, None] * k)).sum(-1)
            du, = torch.autograd.grad(u.sum(), xx, create_graph=True)
            d2u, = torch.autograd.grad(du.sum(), xx, create_graph=True)
            return -d2u + u ** 3 - f
        return r
    w0 = w_true + 0.2 * torch.randn(K, generator=torch.Generator().manual_seed(2))
    w_one, w_split = w0.clone(), w0.clone()
    h1 = gauss_newton_blocks([residual_on(x)], w_one, steps=3)
    h2 = gauss_newton_blocks([residual_on(x[:30]), residual_on(x[30:])], w_split, steps=3)
    assert torch.allclose(w_one, w_split, atol=1e-12)                # identical iterates
    assert [h['accepted'] for h in h1] == [h['accepted'] for h in h2]
    gauss_newton_blocks([residual_on(x[:30]), residual_on(x[30:])], w_split, steps=30)
    assert torch.allclose(w_split, w_true, atol=1e-8)


def test_blocks_and_cg_take_the_same_first_step():
    A, b, _ = linear_problem()
    f = lambda v: torch.tanh(A @ v) - 0.5 * torch.tanh(b)              # nonlinear, well posed
    w1 = torch.zeros(A.shape[1])
    w2 = w1.clone()
    gauss_newton(f, w1, steps=1, cg_rtol=1e-24, cg_iters=500)
    gauss_newton_blocks([f], w2, steps=1)
    assert torch.allclose(w1, w2, atol=1e-9)


# -- exact Jacobians from basis jets (linear decoders) ------------------------------------

def _rb3d(deflation=3.0, n=60, name='rb3d'):
    import yaml
    from braid.train.trainer import build
    from tests.test_pipeline import tiny
    cfg = tiny(yaml.safe_load(open(f'configs/{name}.yaml')))
    cfg['model']['decoder_basis'] = [2, 2, 3] if name == 'rb3d' else [3, 4]
    cfg['problem']['hard_constraints'] = True
    cfg['problem']['deflation'] = deflation
    problem, model = build(cfg)
    x = problem.collocation()[0][:n]
    return problem, model, x


def _jet_residual(problem, model, x, w_fixed, param):
    from braid.train.gauss_newton import JetResidual, basis_jets
    Phi = basis_jets(model.decoder, problem.jets, x, model.decoder.n_weights, batch=7, point_chunk=25)
    return JetResidual(lambda j: problem.residual_from_jets(j, param), Phi, w_fixed, batch=11)


def _autograd_residual(problem, model, x, w_fixed, param):
    def r(t):
        xx = x[None].clone().requires_grad_(True)
        return problem.residual(model.decoder(xx, (w_fixed + t)[None]), xx, param).reshape(-1)
    return r


def test_rb2d_jet_residual_is_the_boussinesq_residual():
    from braid.physics.base import grad
    problem, model, x = _rb3d(None, name='rb2d')
    param = torch.tensor([5000.0])
    xx = x[None].clone().requires_grad_(True)
    u = model.decoder(xx, torch.randn(model.decoder.n_weights)[None])
    ux, uz, p, T = (u[..., c] for c in range(4))
    dux, duz, dp, dT = (grad(f, xx) for f in (ux, uz, p, T))

    def lap(df):
        return grad(df[..., 0], xx)[..., 0] + grad(df[..., 1], xx)[..., 1]
    s = 5000.0
    want = torch.stack([(ux * dux[..., 0] + uz * dux[..., 1] + dp[..., 0] - lap(dux)) / s,
                        (ux * duz[..., 0] + uz * duz[..., 1] + dp[..., 1] - lap(duz) - s * T) / s,
                        (dux[..., 0] + duz[..., 1]) / problem.continuity_scale,
                        (ux * dT[..., 0] + uz * dT[..., 1] - uz - lap(dT)) / problem.energy_scale], -1)
    assert torch.allclose(problem.residual(u, xx, param), want, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('name', ['rb3d', 'rb2d'])
def test_basis_jets_reproduce_the_jets_of_any_weights(name):
    problem, model, x = _rb3d(name=name)
    from braid.train.gauss_newton import basis_jets
    Phi = basis_jets(model.decoder, problem.jets, x, model.decoder.n_weights, batch=7, point_chunk=25)
    assert Phi.shape == (len(x), problem.n_jets, model.decoder.n_weights)
    w = torch.randn(model.decoder.n_weights)
    xx = x[None].clone().requires_grad_(True)
    direct = problem.jets(model.decoder(xx, w[None]), xx).detach()[0]
    assert torch.allclose(Phi @ w, direct, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize('name', ['rb3d', 'rb2d'])
@pytest.mark.parametrize('deflation', [None, 3.0])
def test_jet_residual_and_jacobian_match_autograd(deflation, name):
    from braid.train.gauss_newton import _jacobian
    problem, model, x = _rb3d(deflation, name=name)
    param = torch.tensor([5000.0])
    n = model.decoder.n_weights
    w_fixed, t = torch.randn(n), 0.3 * torch.randn(n)
    fast = _jet_residual(problem, model, x, w_fixed, param)
    slow = _autograd_residual(problem, model, x, w_fixed, param)
    assert torch.allclose(fast(t), slow(t).detach(), rtol=1e-10, atol=1e-12)
    cols = torch.tensor([0, 3, 5, n // 2, n - 1])
    r1, J1 = fast.jacobian(t, cols)
    r2, J2 = _jacobian(slow, t, cols, batch=2)
    assert torch.allclose(r1, r2, rtol=1e-10, atol=1e-12)
    assert torch.allclose(J1, J2, rtol=1e-8, atol=1e-10 * float(J2.abs().max()))


def test_gauss_newton_blocks_with_jets_follows_the_autograd_iterates():
    from braid.train.gauss_newton import gauss_newton_blocks
    problem, model, x = _rb3d()
    param = torch.tensor([5000.0])
    n = model.decoder.n_weights
    w_fixed, t0 = torch.randn(n), 0.1 * torch.randn(n)
    fast = _jet_residual(problem, model, x, w_fixed, param)
    slow = _autograd_residual(problem, model, x, w_fixed, param)
    ta, tb = t0.clone(), t0.clone()
    ha = gauss_newton_blocks([fast], ta, 4)
    hb = gauss_newton_blocks([slow], tb, 4, batch=16)
    assert [h['accepted'] for h in ha] == [h['accepted'] for h in hb]
    assert ha[-1]['new_loss'] < ha[0]['loss']
    assert torch.allclose(ta, tb, rtol=1e-6, atol=1e-8 * float(tb.abs().max()))

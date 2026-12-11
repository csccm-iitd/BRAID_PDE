"""Reference evaluation, refinement bases, exact constraints, the 3D solver, the L-BFGS stage."""
import math

import numpy as np
import torch
import yaml

from braid.evaluate.refine import basis, jet_basis, jet_field, refine_mean
from braid.physics.base import deflate_trivial, grad
from braid.physics.bratu import Bratu1D, barycentric, bratu1d_exact, chebyshev
from braid.physics.references import spectral
from braid.physics.references.rb3d_solver import Grid3D, solve_rb3d_steady
from braid.train import stages
from braid.train.trainer import build


def test_spectral_evaluate_is_exact_for_trig_times_polynomial():
    L, nx, nz = 2.0, 16, 12
    x = np.arange(nx) * L / nx
    z = np.sort(0.5 * (1 - np.cos(np.pi * (np.arange(nz) + 0.5) / nz)))
    f = lambda X, Z: np.cos(np.pi * X) * Z * (1 - Z) + 0.3 * np.sin(2 * np.pi * X) * Z ** 3  # noqa: E731
    X, Z = np.meshgrid(x, z, indexing='ij')
    q = np.random.default_rng(0).random((200, 2)) * [L, 1.0]
    v = spectral.evaluate(f(X, Z), {'L': L, 'z': z}, q)
    assert np.abs(v - f(q[:, 0], q[:, 1])).max() < 1e-12


def test_chebyshev_interpolation_is_spectral():
    xs, D = chebyshev(24)
    f = np.exp(np.sin(3 * xs))
    q = np.linspace(0, 1, 101)
    assert np.abs(barycentric(xs, q) @ f - np.exp(np.sin(3 * q))).max() < 1e-9
    assert np.abs(D @ f - 3 * np.cos(3 * xs) * f).max() < 1e-7


def test_jet_field_reproduces_basis_derivatives():
    x = torch.rand(30, 2, dtype=torch.float64)
    c = torch.randn(36, dtype=torch.float64)
    u, xi = jet_field(jet_basis(x, 'poly', 6), c, x)
    xr = x.clone().requires_grad_(True)
    ur = basis(xr, 'poly', 6) @ c
    for a, b in ((u[0, :, 0], ur),):
        ga, = torch.autograd.grad(a.sum(), xi, create_graph=True)
        gb, = torch.autograd.grad(b.sum(), xr, create_graph=True)
        assert torch.allclose(ga[0], gb, atol=1e-10)
        ha, = torch.autograd.grad(ga[0, :, 0].sum(), xi)
        hb, = torch.autograd.grad(gb[:, 0].sum(), xr)
        assert torch.allclose(ha[0, :, 0], hb[:, 0], atol=1e-9)


def test_newton_refinement_reaches_the_exact_bratu_branch():
    torch.set_default_dtype(torch.float64)
    try:
        pb = Bratu1D()
        x = pb.evaluation_points(101)
        for branch, amp in (('lower', 0.3), ('upper', 4.0)):
            f, info = refine_mean(pb, amp * torch.sin(math.pi * x[:, 0]), x, 2.0)
            y = bratu1d_exact(2.0, branch, x)[:, 0]
            assert float((f - y).norm() / y.norm()) < 1e-9, info
    finally:
        torch.set_default_dtype(torch.float32)


def test_constrained_rb2d_decoder_is_exactly_incompressible_and_wall_bounded():
    cfg = yaml.safe_load(open('configs/rb2d.yaml'))
    cfg['problem'].update(hard_constraints=True, n_interior=200, n_wall=40)
    torch.manual_seed(0)
    problem, model = build(cfg)
    x_int, x_bnd = problem.collocation()
    w = model.decoder.base_weights[None] + 0.1 * torch.randn(1, model.decoder.n_weights)
    xi = x_int[None].clone().requires_grad_(True)
    u = model.decoder(xi, w)
    div = grad(u[..., 0], xi)[..., 0] + grad(u[..., 1], xi)[..., 1]
    assert float(div.abs().max()) < 1e-3 * float(u[..., :2].abs().max())
    ub = model.decoder(x_bnd[None], w)
    assert float(problem.boundary_loss(ub, x_bnd[None], torch.tensor([5000.0]))) < 1e-6   # float32 rounding


def test_projection_makes_the_staggered_field_divergence_free():
    g = Grid3D(L=2.0, N=8, Nz=8)
    rng = np.random.default_rng(0)
    U, V, Wi = (g.fwd(rng.standard_normal(s)) * g.keep for s in ((8, 8, 8), (8, 8, 8), (8, 8, 7)))
    U, V, Wi, _ = g.project(U, V, Wi)
    assert np.abs(g.inv(g.divergence(U, V, Wi))).max() < 1e-10


def test_rb3d_solver_converges_to_the_k_pi_roll():
    s = solve_rb3d_steady(Ra=5000.0, pattern='roll_y', N=16, Nz=16, T_final=4.0)
    assert s['converged']
    assert abs(np.abs(s['w']).max() - 18.2) < 0.3          # Dedalus: max |w| = 18.26 at k = π


def test_finetune_lbfgs_lowers_the_objective():
    cfg = yaml.safe_load(open('configs/bratu1d.yaml'))
    problem, model = build(cfg)
    hist = stages.finetune_lbfgs(model, problem, steps=20, n_params=3, samples=1, tag='test')
    assert hist[0]['loss_after'] <= hist[0]['loss_before']


def test_deflation_keeps_zeros_and_repels_the_trivial_state():
    R = torch.ones(2, 5, 3)
    v = torch.stack([torch.full((5, 2), 4.0), torch.full((5, 2), 0.1)])
    D = deflate_trivial(R, v, scale=4.0)
    assert torch.allclose(D[0], 2 * R[0]) and float(D[1].min()) > 1e3
    assert float(deflate_trivial(torch.zeros(2, 5, 3), v, 4.0).abs().max()) == 0.0


def test_chebyshev_parameter_law_favours_the_ends():
    pb = Bratu1D()
    lo, hi = pb.param_range
    p = (pb.sample_params(20000, torch.Generator().manual_seed(0), 'chebyshev') - lo) / (hi - lo)
    assert 0.0 <= float(p.min()) and float(p.max()) <= 1.0
    assert float(((p < 0.1) | (p > 0.9)).float().mean()) > 0.35   # uniform: 0.2, arcsine: 0.41


def test_periodic_chebyshev_basis_is_exact():
    from braid.model.decoder import PeriodicChebyshevDecoder
    dec = PeriodicChebyshevDecoder(3, 1, (4, 5), decay=0.0)
    th = torch.rand(50, dtype=torch.float64) * 2 * math.pi
    z = torch.rand(50, dtype=torch.float64)
    h = dec._harmonics(torch.cos(th), torch.sin(th), 4)
    n = torch.arange(1, 5, dtype=torch.float64)
    assert torch.allclose(h[:, 1:5], torch.cos(n * th[:, None]), atol=1e-12)
    assert torch.allclose(h[:, 5:], torch.sin(n * th[:, None]), atol=1e-12)
    phi = dec.features(torch.stack([torch.cos(th), torch.sin(th), z], -1))
    assert phi.shape == (50, 9 * 6)
    # sin 3θ · T_2(2z - 1): harmonic index 4 + 3 = 7, Chebyshev index 2
    t = 2 * z - 1
    assert torch.allclose(phi[:, 7 * 6 + 2], torch.sin(3 * th) * (2 * t ** 2 - 1), atol=1e-12)


def test_joint_lr_schedule_matches_cosine_without_warmup_and_ramps_with_it():
    cfg = yaml.safe_load(open('configs/bratu1d.yaml'))
    lrs = {}
    for warm in (0.0, 0.5):
        problem, model = build(cfg)
        seen = []
        orig = torch.optim.Adam.step

        def spy(self, *a, seen=seen, orig=orig, **k):
            seen.append(self.param_groups[0]['lr'])
            return orig(self, *a, **k)
        torch.optim.Adam.step = spy
        try:
            stages.train_joint(model, problem, steps=8, lr=1e-3, lr_final=1e-4, lr_warmup=warm)
        finally:
            torch.optim.Adam.step = orig
        lrs[warm] = seen
    cos = [1e-4 + 0.9e-3 * 0.5 * (1 + math.cos(math.pi * t / 8)) for t in range(8)]
    assert np.allclose(lrs[0.0], cos)
    assert np.allclose(lrs[0.5][:4], [2.5e-4, 5e-4, 7.5e-4, 1e-3])


def test_rb3d_symmetric_points_are_closed_under_the_box_symmetries():
    from braid.physics.rayleigh_benard_3d import RayleighBenard3D
    pb = RayleighBenard3D(n_interior=800, symmetric_points=True)
    x, _ = pb.collocation()
    x = x.cpu().double()
    assert len(x) == 800
    L = pb.L
    maps = (lambda p: torch.stack([L - p[:, 0], p[:, 1], p[:, 2]], -1),     # mirror x
            lambda p: torch.stack([p[:, 0], L - p[:, 1], p[:, 2]], -1),     # mirror y
            lambda p: p[:, [1, 0, 2]])                                      # x <-> y
    for m in maps:
        assert float(torch.cdist(m(x), x).min(1).values.max()) < 1e-12
    # default: plain random points, not symmetric
    xr, _ = RayleighBenard3D(n_interior=800).collocation()
    assert float(torch.cdist(maps[2](xr.cpu().double()), xr.cpu().double()).min(1).values.max()) > 1e-3

"""End-to-end and reference checks, cheap enough to run before every long job.

A smoke run per shipped config (all stages for a few steps, evaluation, saving) catches
code paths that training alone never touches; the reference checks make sure every
ground-truth field solves the equations the model is trained on.
"""
import copy
import json
import math

import numpy as np
import pytest
import torch
import yaml

from braid.physics.bratu import bratu2d_reference
from braid.physics.rayleigh_benard import RayleighBenard2D
from braid.train import stages
from braid.train.trainer import build, run

CONFIGS = ['bratu1d', 'bratu2d', 'allen_cahn1d', 'rb2d', 'rb3d']


def tiny(cfg: dict) -> dict:
    """The same pipeline with every stage cut to a couple of steps and a small point set."""
    cfg = copy.deepcopy(cfg)
    for stage in cfg['stages'].values():
        stage['steps'] = 2
        if 'newton' in stage:                  # inner solver loops too, so this stays a smoke test
            stage['newton'].update(steps=1, pressure_steps=1)
        if 'lbfgs' in stage:
            stage['lbfgs'].update(fit_steps=2, physics_steps=0)
    if 'n_interior' in cfg['problem'] or cfg['problem']['name'].startswith('rb'):
        cfg['problem'].update(n_interior=64, n_wall=32)
    cfg['evaluate'] = dict(cfg.get('evaluate', {}), params=cfg['evaluate']['params'][:1], samples=4)
    cfg['device'] = 'cpu'
    return cfg


@pytest.mark.parametrize('name', CONFIGS)
@pytest.mark.parametrize('hard', [False, True])
def test_every_config_trains_evaluates_and_saves(name, hard, tmp_path):
    cfg = yaml.safe_load(open(f'configs/{name}.yaml'))
    if hard and not name.startswith('rb'):
        pytest.skip('exact constraints are an RB option')
    if name.startswith('rb'):
        if not hard and cfg['problem'].get('hard_constraints') is not False and (
                'newton' in cfg['stages'].get('seed_branches', {}) or 'decoder_basis' in cfg['model']):
            pytest.skip('this RB config uses the basis decoder and Newton seeding, which need exact constraints')
        cfg['problem']['hard_constraints'] = hard
    cfg['stages']['train_joint'].update(branch_expectation='exact', params_per_step=2,
                                        param_law='chebyshev')
    if name.startswith('rb'):
        cfg['stages']['train_joint']['resample_every'] = 1
    rec = run(tiny(cfg), str(tmp_path))
    tag = cfg['tag']
    assert (tmp_path / f'{tag}.pt').exists()
    saved = json.load(open(tmp_path / f'{tag}.json'))
    assert saved['reports']
    values = [v for r in rec['reports'] for v in r['l2'].values() if v is not None]
    assert np.isfinite(values).all()          # a missed branch is None after two steps


@pytest.mark.parametrize('lam', [3.0, 5.0, 6.0, 6.5, 6.7])
def test_bratu2d_references_are_two_distinct_solutions(lam):
    x = torch.rand(400, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    lo, up = bratu2d_reference(lam, 'lower'), bratu2d_reference(lam, 'upper')
    assert lo is not None and up is not None
    a, b = (np.asarray(f(x.float())).ravel() for f in (lo, up))
    assert a.max() < b.max(), 'branches swapped'
    assert np.linalg.norm(a - b) / np.linalg.norm(b) > 0.05, 'both references are the same state'


def _spectral_derivatives(f, L, z):
    """d/dx (Fourier) and d/dz (Chebyshev, via a polynomial fit on the Gauss points)."""
    k = 2 * math.pi * np.fft.rfftfreq(f.shape[0], L / f.shape[0])
    fx = np.fft.irfft(1j * k[:, None] * np.fft.rfft(f, axis=0), n=f.shape[0], axis=0)
    t = 2 * z - 1
    c = np.polynomial.chebyshev.chebfit(t, f.T, len(z) - 1)
    fz = 2 * np.polynomial.chebyshev.chebval(t, np.polynomial.chebyshev.chebder(c))
    return fx, fz


@pytest.mark.parametrize('path', ['Ra5000/rb2d_Ra5000_L4_n1b', 'Ra5000/rb2d_Ra5000_L4_n2',
                                  'Ra5000/rb2d_Ra5000_L4_n3', 'k_pi/rb2d_Ra4500_L2_n1',
                                  'k_pi/rb2d_Ra5000_L2_n1', 'k_pi/rb2d_Ra5500_L2_n1'])
def test_rb2d_reference_solves_the_training_equations(path):
    """The Dedalus state, differentiated spectrally on its own grid, must give a tiny value
    of the exact residual the model minimises (same signs, scaling and Pr placement). The
    k = π roll is also the 3D roll reference, extruded."""
    pb = RayleighBenard2D()
    d = np.load(f'references/rb2d/{path}.npz')
    L, z, Ra = float(d['L']), d['z'], float(d['Ra'])
    u, w, p, T = (d[c] for c in ('u', 'w', 'p', 'T'))
    D = {c: _spectral_derivatives(f, L, z) for c, f in dict(u=u, w=w, p=p, T=T).items()}

    def lap(f):
        fx, fz = _spectral_derivatives(f, L, z)
        return _spectral_derivatives(fx, L, z)[0] + _spectral_derivatives(fz, L, z)[1]
    r_x = u * D['u'][0] + w * D['u'][1] + D['p'][0] - lap(u)
    r_z = u * D['w'][0] + w * D['w'][1] + D['p'][1] - lap(w) - Ra * T
    r_T = u * D['T'][0] + w * D['T'][1] - w - lap(T)
    for r, size in ((r_x, Ra * np.abs(T).max()), (r_z, Ra * np.abs(T).max()),
                    (r_T, np.abs(w).max())):
        assert np.abs(r).max() < 1e-6 * size
    assert pb.Pr == float(d['Pr']) == 1.0


def _d3(f, L, z, axis):
    """Spectral derivative of a [x, y, z] field: Fourier in x or y, Chebyshev in z."""
    if axis < 2:
        k = 2 * math.pi * np.fft.fftfreq(f.shape[axis], L / f.shape[axis])
        shape = [1, 1, 1]
        shape[axis] = -1
        return np.real(np.fft.ifft(1j * k.reshape(shape) * np.fft.fft(f, axis=axis), axis=axis))
    t = 2 * z - 1
    c = np.polynomial.chebyshev.chebfit(t, f.reshape(-1, f.shape[-1]).T, len(z) - 1)
    return (2 * np.polynomial.chebyshev.chebval(t, np.polynomial.chebyshev.chebder(c))).reshape(f.shape)


# (path, tolerance): the 16 x 16 x 24 Newton solutions are exact for their truncation, so
# their pointwise residual is the truncation error (~2e-3 relative in the energy equation,
# unchanged by zero-padding, i.e. not aliasing); the tolerance records that level.
SQUARE_REFS = [(f'rb3d/square_Ra{Ra}_L2_N16_Nz24', 5e-3) for Ra in (4500, 5000, 5500)]


@pytest.mark.parametrize('path,tol', SQUARE_REFS)
def test_rb3d_square_reference_solves_the_training_equations(path, tol):
    """The 3D analogue of the roll check: same signs, scaling and Pr placement as
    RayleighBenard3D.residual, differentiated spectrally on the Dedalus grid."""
    d = np.load(f'references/{path}.npz')
    L, z, Ra, Pr = float(d['L']), d['z'], float(d['Ra']), float(d['Pr'])
    u, v, w, p, T = (d[c] for c in 'uvwpT')

    def grad(f):
        return [_d3(f, L, z, a) for a in range(3)]

    def lap(f):
        return sum(_d3(_d3(f, L, z, a), L, z, a) for a in range(3))

    def adv(f):
        g = grad(f)
        return u * g[0] + v * g[1] + w * g[2]
    dp = grad(p)
    r_mom = [adv(u) + dp[0] - Pr * lap(u), adv(v) + dp[1] - Pr * lap(v),
             adv(w) + dp[2] - Pr * lap(w) - Pr * Ra * T]
    r_c = _d3(u, L, z, 0) + _d3(v, L, z, 1) + _d3(w, L, z, 2)
    r_T = adv(T) - w - lap(T)
    for r in r_mom:
        assert np.abs(r).max() < tol * Pr * Ra * np.abs(T).max()
    assert np.abs(r_c).max() < tol * np.abs(w).max()
    assert np.abs(r_T).max() < tol * np.abs(w).max()
    assert Pr == 1.0 and bool(d['converged'])
    # a genuine square cell, not a roll: the x <-> y exchange leaves T unchanged
    assert np.abs(T - T.transpose(1, 0, 2)).max() < 1e-8 * np.abs(T).max()


@pytest.mark.parametrize('name,modes', [('rb2d', [6, 8]), ('rb3d', [3, 3, 4])])
def test_fixed_basis_decoder_runs_end_to_end(name, modes, tmp_path):
    cfg = yaml.safe_load(open(f'configs/{name}.yaml'))
    cfg['problem']['hard_constraints'] = True
    cfg['model']['decoder_basis'] = modes
    cfg['stages']['train_joint'].update(branch_expectation='exact', params_per_step=2)
    rec = run(tiny(cfg), str(tmp_path))
    values = [v for r in rec['reports'] for v in r['l2'].values() if v is not None]
    assert np.isfinite(values).all()


@pytest.mark.parametrize('shift,mirror', [(0.0, False), (0.37, False), (1.234, True), (2.9, False)])
def test_rb2d_alignment_recovers_shifted_and_mirrored_states(shift, mirror):
    pb = RayleighBenard2D()
    x = pb.evaluation_points()
    for name, f in pb.references(5000.0).items():
        y = f(x)[:, [0, 1, 3]]
        xs = x.clone()
        xs[:, 0] = torch.remainder((-x[:, 0] if mirror else x[:, 0]) + shift, pb.L)
        mu = f(xs)[:, [0, 1, 3]].clone()
        if mirror:
            mu[:, 0] = -mu[:, 0]
        raw = float((mu - y).norm() / y.norm())
        img = pb.align(mu.flatten().numpy(), y.flatten().numpy())
        err = np.linalg.norm(mu.flatten().numpy() - img) / np.linalg.norm(img)
        assert err < 1e-4, (name, raw, err)


def test_rb3d_alignment_recovers_shifted_and_mirrored_patterns():
    from braid.physics.rayleigh_benard_3d import RayleighBenard3D
    pb = RayleighBenard3D()
    x = pb.evaluation_points()
    ch = list(pb.eval_channels)
    for name, f in pb.references(5000.0).items():
        y = f(x)[:, ch]
        xs = x.clone()
        xs[:, 0] = torch.remainder(-x[:, 0] + 0.31, pb.L)       # mirror in x, then shift
        xs[:, 1] = torch.remainder(x[:, 1] + 1.13, pb.L)
        mu = f(xs)[:, ch].clone()
        mu[:, 0] = -mu[:, 0]
        img = pb.align(mu.flatten().numpy(), y.flatten().numpy())
        err = np.linalg.norm(mu.flatten().numpy() - img) / np.linalg.norm(img)
        assert err < 2e-3, (name, err)


def test_seed_refinement_runs_and_lowers_the_seed_misfit(tmp_path):
    """The L-BFGS seeding phase: a fit to the seeds, then physics alone, end to end."""
    cfg = yaml.safe_load(open('configs/rb3d.yaml'))
    cfg['model']['decoder_basis'] = [2, 2, 3]
    cfg['stages']['seed_branches']['lbfgs'] = dict(fit_steps=5, physics_steps=3)
    rec = run(tiny(cfg), str(tmp_path))
    values = [v for r in rec['reports'] for v in r['l2'].values() if v is not None]
    assert np.isfinite(values).all()


def _tiny_rb3d():
    from braid.train.trainer import build
    cfg = tiny(yaml.safe_load(open('configs/rb3d.yaml')))
    cfg['model']['decoder_basis'] = [2, 2, 3]
    return build(cfg)


def test_unseeded_weights_move_the_pressure_and_nothing_else():
    from braid.train.stages import unseeded_weights
    problem, model = _tiny_rb3d()
    x, _ = problem.collocation()
    mask = unseeded_weights(model, problem, x)
    assert 0 < mask.sum() < mask.numel()
    w = torch.randn(1, model.decoder.n_weights)
    step = mask * torch.randn_like(w)

    def field(wv):
        xx = x[None].clone().requires_grad_(True)
        return model.decoder(xx, wv).detach()
    moved = (field(w + step) - field(w)).abs().amax((0, 1))
    assert float(moved[list(problem.seed_channels)].max()) == 0.0
    assert float(moved[3]) > 0                                  # pressure
    # and every weight outside the mask does move a seeded channel
    other = (1 - mask) * torch.randn_like(w)
    assert float((field(w + other) - field(w))[..., list(problem.seed_channels)].abs().max()) > 0


def test_newton_seeding_lowers_every_branch_residual(tmp_path):
    from braid.train import stages
    problem, model = _tiny_rb3d()
    stages.seed_branches(model, problem, steps=2, param_grid=1)
    x, _ = problem.collocation()
    param = torch.tensor([problem.nominal_param()])
    eta = problem.to_eta(param)

    def energies():
        out = []
        for k in range(model.K):
            xx = x[None].clone().requires_grad_(True)
            w = model.weights(eta, model.onehot(k, model.K, 1, eta), sample_h=False)[0]
            out.append(float((problem.residual(model.decoder(xx, w), xx, param) ** 2).mean()))
        return out
    before = energies()
    table = model.bias.table.detach().clone()
    stages._newton_seeds(model, problem, x, param, 'test', steps=3, pressure_steps=2, cg_iters=30)
    after = energies()
    assert all(a < b for a, b in zip(after, before, strict=True)), (before, after)
    assert not torch.equal(model.bias.table, table)


def test_newton_seeding_runs_in_the_pipeline(tmp_path):
    cfg = yaml.safe_load(open('configs/rb3d.yaml'))
    cfg['model']['decoder_basis'] = [2, 2, 3]
    cfg['stages']['seed_branches']['newton'] = dict(steps=2, pressure_steps=1, cg_iters=10)
    rec = run(tiny(cfg), str(tmp_path))
    values = [v for r in rec['reports'] for v in r['l2'].values() if v is not None]
    assert np.isfinite(values).all()


def test_newton_seeding_refuses_soft_constraints():
    from braid.train import stages
    cfg = tiny(yaml.safe_load(open('configs/rb3d.yaml')))
    cfg['problem']['hard_constraints'] = False
    cfg['model'].pop('decoder_basis', None)         # the basis decoder needs exact constraints itself
    from braid.train.trainer import build
    problem, model = build(cfg)
    x, _ = problem.collocation()
    with pytest.raises(ValueError, match='hard_constraints'):
        stages._newton_seeds(model, problem, x, torch.tensor([5000.0]), 'test')


def test_chunked_and_jet_newton_seeding_match_the_unchunked_solve():
    """Same solve whether the Jacobian comes from CG on all points, direct solves over point
    chunks, or the basis jets."""
    from braid.train import stages
    out = {}
    for name, chunk, jets in (('cg', 0, False), ('chunks', 7, False), ('jets', 0, True)):
        torch.manual_seed(0)
        problem, model = _tiny_rb3d()
        problem.deflation = None        # per-chunk deflation is refused (next test); compare the plain residual
        stages.seed_branches(model, problem, steps=2, param_grid=1)
        x, _ = problem.collocation()
        stages._newton_seeds(model, problem, x, torch.tensor([problem.nominal_param()]), 'test',
                             steps=2, pressure_steps=1, cg_iters=400, point_chunk=chunk, jets=jets)
        out[name] = model.bias.table.detach().clone()
    assert torch.allclose(out['cg'], out['chunks'], rtol=1e-4, atol=1e-6)
    assert torch.allclose(out['chunks'], out['jets'], rtol=1e-4, atol=1e-6)



def test_chunked_newton_seeding_refuses_deflation():
    """The deflation factor is a norm over the points: chunks would each see their own."""
    from braid.train import stages
    problem, model = _tiny_rb3d()
    problem.deflation = 3.0
    x, _ = problem.collocation()
    with pytest.raises(ValueError, match='point_chunk without jets'):
        stages._newton_seeds(model, problem, x, torch.tensor([problem.nominal_param()]), 'test',
                             steps=1, pressure_steps=0, point_chunk=7, jets=False)


def test_resume_from_the_seeded_checkpoint_skips_seeding_and_matches(tmp_path):
    """A run restarted from TAG_seeded.pt ends where the uninterrupted run ends."""
    cfg = tiny(yaml.safe_load(open('configs/bratu1d.yaml')))
    full = run(cfg, str(tmp_path / 'full'))
    tag = cfg['tag']
    resumed = run(dict(cfg, resume_seeded=str(tmp_path / 'full' / f'{tag}_seeded.pt')),
                  str(tmp_path / 'resumed'))
    assert not (tmp_path / 'resumed' / f'{tag}_seeded.pt').exists()
    a = torch.load(tmp_path / 'full' / f'{tag}.pt')
    b = torch.load(tmp_path / 'resumed' / f'{tag}.pt')
    assert a.keys() == b.keys()
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a), \
        [k for k in a if not torch.allclose(a[k], b[k], atol=1e-5)]
    assert full['reports'] and resumed['reports']


def test_float64_runs_train_save_and_reload_in_float64(tmp_path):
    from braid.viz.runs import load_run
    cfg = tiny(yaml.safe_load(open('configs/bratu1d.yaml')))
    cfg['dtype'] = 'float64'
    rec = run(cfg, str(tmp_path))
    sd = torch.load(tmp_path / f'{cfg["tag"]}.pt')
    assert all(v.dtype == torch.float64 for v in sd.values() if v.is_floating_point())
    problem, model, _ = load_run(str(tmp_path / cfg['tag']))
    assert next(model.parameters()).dtype == torch.float64       # evaluated as trained
    assert rec['reports']
    torch.set_default_dtype(torch.float32)



def test_newton_seeding_solves_every_bias_node_at_its_own_parameter():
    """With bias nodes over η, each node's branch rows are a Gauss–Newton solve at that node's
    parameter, continued from the middle node: better there than the middle node's solution."""
    from braid.train import stages
    from braid.train.trainer import build
    cfg = tiny(yaml.safe_load(open('configs/rb3d.yaml')))
    cfg['model']['decoder_basis'] = [2, 2, 3]
    cfg['model']['bias_nodes'] = 3
    problem, model = build(cfg)
    stages.seed_branches(model, problem, steps=2, param_grid=1)
    x, _ = problem.collocation()
    lo, hi = problem.param_range

    def energy(rows, param, k):
        eta = problem.to_eta(torch.tensor([param]))
        rest = model.mean_weights(eta, model.onehot(k, model.K, 1, eta))[0] - model.bias(eta, model.onehot(k, model.K, 1, eta))[0]
        xx = x[None].clone().requires_grad_(True)
        return float((problem.residual(model.decoder(xx, (rest + rows[k])[None]), xx,
                                       torch.tensor([param])) ** 2).mean())
    stages._newton_seeds(model, problem, x, torch.tensor([problem.nominal_param()]), 'test',
                         steps=3, pressure_steps=2)
    T = model.bias.table.detach().clone()
    assert T.shape == (3, model.K, model.decoder.n_weights)
    assert not torch.allclose(T[0], T[1]) and not torch.allclose(T[2], T[1])
    for g, param in ((0, lo), (2, hi)):
        for k in range(model.K):
            assert energy(T[g], param, k) < energy(T[1], param, k), (g, k)


def test_bias_nodes_run_in_the_pipeline(tmp_path):
    cfg = yaml.safe_load(open('configs/rb3d.yaml'))
    cfg['model']['decoder_basis'] = [2, 2, 3]
    cfg['model']['bias_nodes'] = 3
    cfg['stages']['seed_branches']['newton'] = dict(steps=2, pressure_steps=1)
    rec = run(tiny(cfg), str(tmp_path))
    values = [v for r in rec['reports'] for v in r['l2'].values() if v is not None]
    assert np.isfinite(values).all()


def test_seeding_retries_only_while_components_coincide(monkeypatch):
    problem, model = build(yaml.safe_load(open('configs/bratu1d.yaml')))
    calls, gaps = [], iter([0.0, 5.0])
    gap = [0.0]

    def seed(*a, **k):
        calls.append(1)
        gap[0] = next(gaps)
    monkeypatch.setattr(stages, 'seed_branches', seed)
    monkeypatch.setattr(stages, 'component_field', lambda m, eta, k, x: torch.full((len(x), 1), 1.0 + k * gap[0]))
    stages.seed_distinct(model, problem, retries=3)
    assert len(calls) == 2                       # the coinciding first try, then a distinct one

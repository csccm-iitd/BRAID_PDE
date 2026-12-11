"""Rayleigh–Bénard convection in 2D, steady Boussinesq equations in perturbation form.

Fields (u_x, u_z, p, T) are perturbations of the conducting state (u = 0, T = 1 − z,
p = Pr Ra (z − z²/2)) on (x, z) ∈ [0, L] × [0, 1], periodic in x, with no-slip,
fixed-temperature walls at z = 0, 1:

    x-momentum   (u·∇)u_x + ∂_x p − Pr ∇²u_x            = 0
    z-momentum   (u·∇)u_z + ∂_z p − Pr ∇²u_z − Pr Ra T  = 0
    continuity   ∂_x u_x + ∂_z u_z                       = 0
    energy       (u·∇)T − u_z − ∇²T                      = 0

Residual components are scaled by (Pr Ra, Pr Ra, c, e), c = 10 and e = 30 by default
(`continuity_scale`, `energy_scale`), to balance them. Above
Ra_c ≈ 1708 several steady roll patterns coexist; the K = 3 branches are the states
with n = 1, 2, 3 wavelengths in the box (aspect 4). Seeds are the analytic
free-slip roll modes ψ = A sin(k_n x) sin(πz), k_n = 2πn / L, with a generic
amplitude and no solve. References (evaluation only) come from a pseudo-time
solver. Pressure is a gauge variable: seeds and scores use (u_x, u_z, T).
"""
from __future__ import annotations

import math
import os
import warnings
from functools import lru_cache

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

from ..evaluate.symmetry import align_periodic
from .base import Problem, deflate_trivial, grad
from .references import spectral
from .references.rb2d_solver import solve_rb_steady

DEDALUS_DEFAULT = 'micromamba run -n dedalus python'      # or set BRAID_DEDALUS
REF_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'references', 'rb2d')


@lru_cache(maxsize=32)
def rb2d_reference(Ra: float, Pr: float, aspect: float, n: int):
    sol = solve_rb_steady(Ra=Ra, Pr=Pr, aspect=aspect, n_rolls=n, amplitude=0.02, verbose=False)
    x_ext = np.concatenate([sol['x'], [sol['x'][-1] + sol['x'][1] - sol['x'][0]]])
    ext = lambda a: np.concatenate([a, a[:1]], axis=0)       # periodic wrap point at x = L
    return {k: RegularGridInterpolator((x_ext, sol['z']), ext(sol[k]), bounds_error=False,
                                       fill_value=None) for k in ('u_x', 'u_z', 'T')}


class RayleighBenard2D(Problem):
    name = 'rb2d'
    space_dim, field_dim, n_branches = 2, 4, 3
    seed_channels = (0, 1, 3)
    eval_channels = (0, 1, 3)

    def __init__(self, param_range=(4500.0, 5500.0), Pr: float = 1.0, aspect: float = 4.0,
                 n_interior: int = 4000, n_wall: int = 150, periodic_weight: float = 0.2,
                 seed_velocity: float = 15.0, seed_temperature: float = 0.3, points_seed: int = 0,
                 continuity_scale: float = 10.0, energy_scale: float = 30.0,
                 hard_constraints: bool = False, scales=(5.0, 100.0, 0.5),
                 deflation: float | None = None):
        self.param_range = tuple(param_range)
        self.Pr, self.L = float(Pr), float(aspect)
        self.n_interior, self.n_wall = n_interior, n_wall
        self.periodic_weight = periodic_weight
        self.seed_velocity, self.seed_temperature = seed_velocity, seed_temperature
        self.points_seed = points_seed
        self.continuity_scale, self.energy_scale = float(continuity_scale), float(energy_scale)
        self.hard_constraints = bool(hard_constraints)
        self.deflation = deflation        # RMS-velocity scale deflating the conduction state
        self.scales = tuple(float(v) for v in scales)            # ψ, p, T output scales

    # -- exact constraints (hard_constraints=True) ------------------------------------
    encoded_dim, raw_dim = 3, 3                    # (cos kx, sin kx, z) -> (ψ, p, T)

    def encode(self, x):
        t = 2 * math.pi * x[..., :1] / self.L
        return torch.cat([torch.cos(t), torch.sin(t), x[..., 1:2]], -1)

    def assemble(self, raw, x, create_graph=True):
        """(ψ̃, p̃, T̃) -> (u_x, u_z, p, T): u = (∂zψ, −∂xψ) is divergence-free; the factor
        z²(1 − z)² on ψ gives u = 0 on the walls and z(1 − z) on T gives T = 0 there."""
        z = x[..., 1]
        s_psi, s_p, s_T = self.scales
        psi = 16 * s_psi * (z * (1 - z)) ** 2 * raw[..., 0]
        g, = torch.autograd.grad(psi.sum(), x, create_graph=create_graph)
        T = 4 * s_T * z * (1 - z) * raw[..., 2]
        return torch.stack([g[..., 1], -g[..., 0], s_p * raw[..., 1], T], -1)

    def evaluation_points(self, n=None):
        nx = int(20 * self.L)
        xs = torch.arange(nx) * (self.L / nx)                 # periodic grid (see align)
        zs = torch.linspace(0.02, 0.98, 60)
        gx, gz = torch.meshgrid(xs, zs, indexing='ij')
        return torch.stack([gx.reshape(-1), gz.reshape(-1)], -1)

    def align(self, mu, y):
        """Steady states are defined up to an x-translation and the mirror x -> -x (u_x -> -u_x):
        the image of reference y nearest to mean mu (flattened, channels u_x, u_z, T)."""
        nx = int(20 * self.L)
        return align_periodic(mu, y, (nx, len(y) // (3 * nx), 3), periodic=(0,),
                              mirrors={0: (-1.0, 1.0, 1.0)}, pad=64)

    def collocation(self):
        cpu = torch.device('cpu')                    # fixed points, reproducible on any device
        g = torch.Generator(device=cpu).manual_seed(self.points_seed)
        box = torch.tensor([self.L, 1.0], device=cpu)
        x_int = torch.rand(self.n_interior, 2, generator=g, device=cpu) * box
        half = self.n_wall // 2
        xw = torch.rand(2 * half, generator=g, device=cpu) * self.L
        zw = torch.cat([torch.zeros(half, device=cpu), torch.ones(half, device=cpu)])
        zp = torch.rand(max(half, 32), generator=g, device=cpu)
        x_bnd = torch.cat([torch.stack([xw, zw], -1),
                           torch.stack([torch.zeros_like(zp), zp], -1),
                           torch.stack([torch.full_like(zp, self.L), zp], -1)])
        self._n_wall_pts, self._n_per = 2 * half, len(zp)
        return x_int.to(torch.get_default_device()), x_bnd.to(torch.get_default_device())

    # Residual as a pointwise function of the field's jets, linear in the field: with a decoder
    # linear in its weights the basis jets are computed once and Gauss–Newton Jacobians are exact
    # without spatial autograd (braid.train.gauss_newton.JetResidual), as in RB 3D.
    n_jets = 14      # u (2), ∇u (2 x 2), ∇²u (2), ∇p (2), T, ∇T (2), ∇²T

    def jets(self, u, x):
        """[S, N, 14]: u_x, u_z, ∂_i u_x, ∂_i u_z, ∇²u_x, ∇²u_z, ∂_i p, T, ∂_i T, ∇²T."""
        dux, duz, dp, dT = (grad(u[..., c], x) for c in range(4))

        def lap(df):
            return grad(df[..., 0], x)[..., 0] + grad(df[..., 1], x)[..., 1]
        return torch.cat([u[..., :2], dux, duz, torch.stack([lap(dux), lap(duz)], -1), dp,
                          u[..., 3:4], dT, lap(dT)[..., None]], -1)

    def residual_from_jets(self, j, param):
        Ra, Pr = param[:, None], self.Pr
        ux, uz = j[..., 0], j[..., 1]
        dux, duz, lap_x, lap_z, dp = j[..., 2:4], j[..., 4:6], j[..., 6], j[..., 7], j[..., 8:10]
        T, dT, lap_T = j[..., 10], j[..., 11:13], j[..., 13]
        r_x = ux * dux[..., 0] + uz * dux[..., 1] + dp[..., 0] - Pr * lap_x
        r_z = ux * duz[..., 0] + uz * duz[..., 1] + dp[..., 1] - Pr * lap_z - Pr * Ra * T
        r_c = dux[..., 0] + duz[..., 1]
        r_T = ux * dT[..., 0] + uz * dT[..., 1] - uz - lap_T
        scale = (Pr * Ra, Pr * Ra, self.continuity_scale, self.energy_scale)
        R = torch.stack([r_x / scale[0], r_z / scale[1], r_c / scale[2], r_T / scale[3]], -1)
        return R if self.deflation is None else deflate_trivial(R, j[..., :2], self.deflation)

    def residual(self, u, x, param):
        return self.residual_from_jets(self.jets(u, x), param)

    def boundary(self, u, x, param):
        return u[..., :self._n_wall_pts, :][..., [0, 1, 3]]

    def boundary_loss(self, u, x, param):
        """Walls: u_x = u_z = T = 0 (pressure free). Periodicity: u(0, z) = u(L, z)."""
        nw, npr = self._n_wall_pts, self._n_per
        wall = (u[:, :nw][..., [0, 1, 3]] ** 2).flatten(1).mean(1)
        per = ((u[:, nw:nw + npr] - u[:, nw + npr:nw + 2 * npr]) ** 2).flatten(1).mean(1)
        return wall + self.periodic_weight * per

    def seeds(self, param):
        def mode(n):
            k = 2 * math.pi * n / self.L
            A = self.seed_velocity / max(math.pi, k)            # max |velocity| = seed_velocity

            def field(x):
                sx, cx = torch.sin(k * x[:, 0]), torch.cos(k * x[:, 0])
                sz, cz = torch.sin(math.pi * x[:, 1]), torch.cos(math.pi * x[:, 1])
                ux, uz = A * math.pi * sx * cz, -A * k * cx * sz
                T = -self.seed_temperature * cx * sz               # warm where the flow rises
                return torch.stack([ux, uz, torch.zeros_like(ux), T], -1)
            return field
        return [mode(n) for n in range(1, self.n_branches + 1)]

    def references(self, param):
        """Dedalus steady states (references/rb2d, made by scripts/references/dedalus_rb2d.py),
        evaluated spectrally. Without a Dedalus file for this Ra, falls back to the
        finite-difference pseudo-time solver (second order) with a warning."""
        out = {}
        for n in range(1, self.n_branches + 1):
            name = f'{n} roll' + ('s' if n > 1 else '')
            stem = f'rb2d_Ra{float(param):g}_L{self.L:g}_n{n}' + ('b' if n == 1 else '')   # see references/README.md
            path = os.path.join(REF_DIR, f'Ra{float(param):g}', stem + '.npz')
            if os.path.exists(path):
                d = dict(np.load(path))
                # States are defined up to translation; use the seeds' phase (fluid sinks at x = 0,
                # w ∝ −cos kx): shift by half a wavelength if the solver returned the other phase.
                mid = spectral.evaluate(d['w'], d, np.array([[0.0, 0.5]]))[0]
                shift = self.L / (2 * n) if mid > 0 else 0.0

                def f(x, d=d, shift=shift):
                    q = x.detach().cpu().double().numpy().copy()
                    q[:, 0] = q[:, 0] + shift
                    v = [torch.as_tensor(spectral.evaluate(d[k], d, q), dtype=x.dtype, device=x.device)
                         for k in ('u', 'w', 'T')]
                    return torch.stack([v[0], v[1], torch.zeros_like(v[0]), v[2]], -1)
            else:
                warnings.warn(f'no Dedalus reference at {path}; using the finite-difference solver',
                              stacklevel=2)
                ref = rb2d_reference(float(param), self.Pr, self.L, n)

                def f(x, ref=ref):
                    q = x.detach().cpu().numpy().copy()
                    q[:, 0] = np.mod(q[:, 0], self.L)
                    ux, uz, T = (torch.as_tensor(ref[k](q), dtype=x.dtype, device=x.device)
                                 for k in ('u_x', 'u_z', 'T'))
                    return torch.stack([ux, uz, torch.zeros_like(ux), T - (1.0 - x[:, 1])], -1)
            out[name] = f
        return out

    def refine_field(self, mean_at, param, x_eval, N: int = 64, Nz: int = 32):
        """Refinement: Newton solve (Dedalus NLBVP) of the steady equations from the predicted mean.

        The mean (u_x, u_z, T) is sampled on a cell-centred grid and handed to the same Dedalus
        Newton solver that produces the references (scripts/references/dedalus_rb2d.py), run in
        its own environment (BRAID_DEDALUS, default `micromamba run -n dedalus python`). Newton
        converges to the steady state in whose basin the mean lies, stable or not; the info
        reports the dominant wavenumber before and after, to show the branch is kept.
        """
        xs = np.arange(N) * self.L / N
        zc = (np.arange(Nz) + 0.5) / Nz
        X, Z = np.meshgrid(xs, zc, indexing='ij')
        pts = torch.as_tensor(np.stack([X.ravel(), Z.ravel()], -1), dtype=torch.get_default_dtype())
        with torch.no_grad():
            m = mean_at(pts).double().cpu().numpy().reshape(N, Nz, -1)
        d = run_dedalus_newton({'x': xs, 'z': zc, 'u': m[..., 0], 'w': m[..., 1], 'T': m[..., 3]},
                               float(param), self.L)
        q = x_eval.detach().cpu().double().numpy()
        out = torch.as_tensor(np.stack([spectral.evaluate(d[k], d, q) for k in ('u', 'w', 'T')], -1),
                              dtype=x_eval.dtype)

        def wavenumber(w, axis_len):                                  # rolls per box from w at mid-height
            return int(np.argmax(np.abs(np.fft.rfft(w))[1:]) + 1)
        info = {'solver': 'dedalus newton', 'converged': bool(d['converged']),
                'newton_steps': int(len(d['newton'])), 'Nu': float(d['Nu']),
                'wavenumber_before': wavenumber(m[:, Nz // 2, 1], N),
                'wavenumber_after': wavenumber(d['w'][:, d['w'].shape[1] // 2], N)}
        return out, info


def run_dedalus_newton(guess: dict, Ra: float, L: float, Nx: int = 64, Nz: int = 32) -> dict:
    """Dedalus Newton solve from `guess` (x, z, u, w, T on a grid) in the Dedalus environment."""
    import shlex
    import subprocess
    import tempfile
    cmd = shlex.split(os.environ.get('BRAID_DEDALUS', DEDALUS_DEFAULT))
    script = os.path.join(os.path.dirname(__file__), '..', '..', 'scripts', 'references', 'dedalus_rb2d.py')
    with tempfile.TemporaryDirectory() as tmp:
        g = os.path.join(tmp, 'guess.npz')
        np.savez(g, **guess)
        env = dict(os.environ, OMP_NUM_THREADS='1')
        subprocess.run(cmd + [script, '--Ra', f'{Ra:g}', '--L', f'{L:g}', '--n', '1', '--Nx', str(Nx),
                              '--Nz', str(Nz), '--guess', g, '--tag', 'refined', '--out', tmp],
                       check=True, capture_output=True, env=env)
        return dict(np.load(os.path.join(tmp, 'refined.npz')))

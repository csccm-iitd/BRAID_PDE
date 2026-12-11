"""Rayleigh–Bénard convection in 3D, steady Boussinesq equations in perturbation form.

Fields (u_x, u_y, u_z, p, T) are perturbations of the conducting state on
[0, L] × [0, L] × [0, 1], periodic in x and y, with no-slip, fixed-temperature walls:

    momentum     (u·∇)u + ∇p − Pr ∇²u − Pr Ra T ẑ = 0
    continuity   ∇·u = 0
    energy       (u·∇)T − u_z − ∇²T = 0

Residual components are scaled by (Pr Ra, Pr Ra, Pr Ra, c, e), as in 2D. In an L = 2 box
at Ra ≈ 5000 three steady patterns coexist with one wavelength per box: rolls varying in
x (roll_y), rolls varying in y (roll_x) and the square cell. Seeds are the analytic
linear modes of the three patterns with generic amplitudes (no solve). References
(evaluation only) are Dedalus steady states (see references/README.md); the in-repo
finite-volume solver (references/rb3d_solver.py) cross-checks them to 2e-3 to 4e-3 and is
used only where no Dedalus file exists. Pressure is a gauge variable:
seeds and scores use (u_x, u_y, u_z, T).
"""
from __future__ import annotations

import math
import os
import warnings

import numpy as np
import torch

from ..evaluate.symmetry import align_periodic
from .base import Problem, deflate_trivial, grad
from .references import spectral
from .references.rb3d_solver import PATTERNS, interpolator, rb3d_reference, solve_rb3d_steady

REF_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'references')


class RayleighBenard3D(Problem):
    name = 'rb3d'
    space_dim, field_dim, n_branches = 3, 5, 3
    target_branches = PATTERNS
    seed_channels = (0, 1, 2, 4)
    eval_channels = (0, 1, 2, 4)

    def __init__(self, param_range=(4500.0, 5500.0), Pr: float = 1.0, L: float = 2.0,
                 n_interior: int = 6000, n_wall: int = 400, periodic_weight: float = 0.2,
                 seed_velocity: float = 15.0, seed_temperature: float = 0.3, points_seed: int = 0,
                 continuity_scale: float = 10.0, energy_scale: float = 30.0, ref_grid: int = 32,
                 hard_constraints: bool = False, scales=(3.0, 100.0, 0.5),
                 deflation: float | None = None, symmetric_points: bool = False):
        self.param_range = tuple(param_range)
        self.Pr, self.L = float(Pr), float(L)
        self.n_interior, self.n_wall = n_interior, n_wall
        self.periodic_weight = periodic_weight
        self.seed_velocity, self.seed_temperature = seed_velocity, seed_temperature
        self.points_seed = points_seed
        self.continuity_scale, self.energy_scale = float(continuity_scale), float(energy_scale)
        self.ref_grid = int(ref_grid)
        self.hard_constraints = bool(hard_constraints)
        self.deflation = deflation        # RMS-velocity scale deflating the conduction state
        self.scales = tuple(float(v) for v in scales)            # A, p, T output scales
        # interior points closed under the box's symmetries (mirrors x -> L - x, y -> L - y
        # and the exchange x <-> y), so the discrete residual keeps the symmetries of the
        # equations: random points break them slightly, which biases slow, nearly neutral
        # states (the square cell) toward rolls
        self.symmetric_points = bool(symmetric_points)

    # -- exact constraints (hard_constraints=True) ------------------------------------
    encoded_dim, raw_dim = 5, 5                    # (cos, sin kx, cos, sin ky, z) -> (A, p, T)

    def encode(self, x):
        tx, ty = 2 * math.pi * x[..., :1] / self.L, 2 * math.pi * x[..., 1:2] / self.L
        return torch.cat([torch.cos(tx), torch.sin(tx), torch.cos(ty), torch.sin(ty), x[..., 2:3]], -1)

    def assemble(self, raw, x, create_graph=True):
        """(Ã, p̃, T̃) -> (u, p, T): u = ∇×(z²(1 − z)² A) is divergence-free and vanishes on the
        walls; the factor z(1 − z) on T gives T = 0 there."""
        z = x[..., 2]
        s_a, s_p, s_T = self.scales
        wall = 16 * s_a * (z * (1 - z)) ** 2
        g = [torch.autograd.grad((wall * raw[..., i]).sum(), x, create_graph=create_graph,
                                 retain_graph=True)[0]                    # ∇A_x, ∇A_y, ∇A_z
             for i in range(3)]                                           # (one shared graph)
        ux = g[2][..., 1] - g[1][..., 2]
        uy = g[0][..., 2] - g[2][..., 0]
        uz = g[1][..., 0] - g[0][..., 1]
        T = 4 * s_T * z * (1 - z) * raw[..., 4]
        return torch.stack([ux, uy, uz, s_p * raw[..., 3], T], -1)

    def evaluation_points(self, n=None):
        n = int(n or 20)
        xs = torch.arange(n) * self.L / n
        zs = torch.linspace(0.03, 0.97, 16)
        g = torch.meshgrid(xs, xs, zs, indexing='ij')
        return torch.stack([a.reshape(-1) for a in g], -1)

    def align(self, mu, y, n: int = 20):
        """Patterns are defined up to translations in x and y and the mirrors x -> -x, y -> -y:
        the image of reference y nearest to mean mu (flattened, channels u_x, u_y, u_z, T).
        The x <-> y swap is not used: rolls along x and along y are distinct references."""
        nz = len(y) // (4 * n * n)
        return align_periodic(mu, y, (n, n, nz, 4), periodic=(0, 1),
                              mirrors={0: (-1.0, 1.0, 1.0, 1.0), 1: (1.0, -1.0, 1.0, 1.0)})

    def _symmetrise(self, x):
        """The 8 images of points x [M, 3] under the symmetry group of the square box."""
        imgs = []
        for swap in (False, True):
            y = x[:, [1, 0, 2]] if swap else x
            for mx in (False, True):
                for my in (False, True):
                    z = y.clone()
                    if mx:
                        z[:, 0] = self.L - z[:, 0]
                    if my:
                        z[:, 1] = self.L - z[:, 1]
                    imgs.append(z)
        return torch.cat(imgs)

    def collocation(self):
        cpu = torch.device('cpu')
        g = torch.Generator(device=cpu).manual_seed(self.points_seed)
        box = torch.tensor([self.L, self.L, 1.0], device=cpu)
        if self.symmetric_points:
            x_int = self._symmetrise(torch.rand(-(-self.n_interior // 8), 3, generator=g,
                                                device=cpu) * box)
        else:
            x_int = torch.rand(self.n_interior, 3, generator=g, device=cpu) * box
        half = self.n_wall // 2
        xy = torch.rand(2 * half, 2, generator=g, device=cpu) * self.L
        zw = torch.cat([torch.zeros(half, 1, device=cpu), torch.ones(half, 1, device=cpu)])
        walls = torch.cat([xy, zw], 1)
        m = max(half, 64)
        side = torch.rand(m, 2, generator=g, device=cpu)                  # (other lateral, z)
        zero = torch.zeros(m, device=cpu)
        lo_x = torch.stack([zero, side[:, 0] * self.L, side[:, 1]], -1)
        lo_y = torch.stack([side[:, 0] * self.L, zero, side[:, 1]], -1)
        hi_x, hi_y = lo_x.clone(), lo_y.clone()
        hi_x[:, 0], hi_y[:, 1] = self.L, self.L
        x_bnd = torch.cat([walls, lo_x, hi_x, lo_y, hi_y])
        self._n_wall_pts, self._n_per = len(walls), m
        dev = torch.get_default_device()
        return x_int.to(dev), x_bnd.to(dev)

    # The residual is a pointwise function of the field's jets (values and the derivatives
    # the equations use), and the jets are linear in the field. So for a decoder linear in its
    # weights, the jets of the basis can be computed once and the residual and its exact
    # Jacobian then need no spatial autograd (braid.train.gauss_newton.JetResidual).
    n_jets = 23      # u (3), ∇u (3 x 3), ∇²u (3), ∇p (3), T, ∇T (3), ∇²T

    def jets(self, u, x):
        """[S, N, 23]: u_c, ∂_i u_c (at 3 + 3c + i), ∇²u_c, ∂_i p, T, ∂_i T, ∇²T."""
        vel = [u[..., c] for c in range(3)]
        dv = [grad(f, x) for f in vel]
        dp, dT = grad(u[..., 3], x), grad(u[..., 4], x)

        def lap(df):
            return sum(grad(df[..., i], x)[..., i] for i in range(3))
        return torch.cat([u[..., :3], *dv, torch.stack([lap(d) for d in dv], -1), dp,
                          u[..., 4:5], dT, lap(dT)[..., None]], -1)

    def residual_from_jets(self, j, param):
        Ra, Pr = param[:, None], self.Pr
        vel = [j[..., c] for c in range(3)]
        dv = [j[..., 3 + 3 * c:6 + 3 * c] for c in range(3)]
        lap_v, dp = j[..., 12:15], j[..., 15:18]
        T, dT, lap_T = j[..., 18], j[..., 19:22], j[..., 22]

        def adv(df):
            return sum(vel[i] * df[..., i] for i in range(3))
        r = [adv(dv[c]) + dp[..., c] - Pr * lap_v[..., c] for c in range(3)]
        r[2] = r[2] - Pr * Ra * T
        r_c = sum(dv[i][..., i] for i in range(3))
        r_T = adv(dT) - vel[2] - lap_T
        s = Pr * Ra
        R = torch.stack([r[0] / s, r[1] / s, r[2] / s, r_c / self.continuity_scale,
                         r_T / self.energy_scale], -1)
        return R if self.deflation is None else deflate_trivial(R, j[..., :3], self.deflation)

    def residual(self, u, x, param):
        return self.residual_from_jets(self.jets(u, x), param)

    def boundary(self, u, x, param):
        return u[..., :self._n_wall_pts, :][..., [0, 1, 2, 4]]

    def boundary_loss(self, u, x, param):
        """Walls: u = T = 0 (pressure free). Periodicity in x and y."""
        nw, m = self._n_wall_pts, self._n_per
        wall = (u[:, :nw][..., [0, 1, 2, 4]] ** 2).flatten(1).mean(1)
        a = nw
        per_x = ((u[:, a:a + m] - u[:, a + m:a + 2 * m]) ** 2).flatten(1).mean(1)
        a += 2 * m
        per_y = ((u[:, a:a + m] - u[:, a + m:a + 2 * m]) ** 2).flatten(1).mean(1)
        return wall + self.periodic_weight * (per_x + per_y)

    def seeds(self, param):
        """Divergence-free linear modes of the three patterns, max |velocity| = seed_velocity."""
        k = 2 * math.pi / self.L
        th = self.seed_temperature

        def field(pattern):
            def f(x):
                X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
                sz, cz = torch.sin(math.pi * Z), torch.cos(math.pi * Z)
                zero = torch.zeros_like(X)
                if pattern == 'square':
                    B = self.seed_velocity / max(1.0, math.pi / (2 * k))
                    c = torch.cos(k * X) * torch.cos(k * Y)
                    ux = -B * math.pi / (2 * k) * torch.sin(k * X) * torch.cos(k * Y) * cz
                    uy = -B * math.pi / (2 * k) * torch.cos(k * X) * torch.sin(k * Y) * cz
                else:
                    B = self.seed_velocity / max(1.0, math.pi / k)
                    q = X if pattern == 'roll_y' else Y
                    c = torch.cos(k * q)
                    h = -B * math.pi / k * torch.sin(k * q) * cz
                    ux, uy = (h, zero) if pattern == 'roll_y' else (zero, h)
                return torch.stack([ux, uy, B * c * sz, zero, th * c * sz], -1)
            return f
        return [field(p) for p in PATTERNS]

    def references(self, param):
        """Dedalus steady states, evaluated spectrally (see references/README.md).

        Rolls: the Dedalus 2D roll at k = 2π/L (an exact 3D steady state), extruded along the
        roll axis. Square cell: the Dedalus 3D Newton solution. Each is shifted, if needed, to
        the seeds' phase (rising fluid at the origin). Without a Dedalus file for this Ra,
        falls back to the finite-volume solver with a warning.
        """
        Ra = float(param)
        roll_path = os.path.join(REF_DIR, 'rb2d', 'k_pi', f'rb2d_Ra{Ra:g}_L{self.L:g}_n1.npz')
        sq_path = os.path.join(REF_DIR, 'rb3d', f'square_Ra{Ra:g}_L{self.L:g}_N16_Nz24.npz')
        if not (os.path.exists(roll_path) and os.path.exists(sq_path)):
            warnings.warn(f'no Dedalus references for Ra={Ra:g}; using the finite-volume solver',
                          stacklevel=2)
            return self._fv_references(param)
        roll, sq = dict(np.load(roll_path)), dict(np.load(sq_path))
        half = self.L / 2
        roll_shift = 0.0 if spectral.evaluate(roll['w'], roll, np.array([[0.0, 0.5]]))[0] > 0 else half
        sq_shift = 0.0 if spectral.evaluate(sq['w'], sq, np.array([[0.0, 0.0, 0.5]]))[0] > 0 else half

        def as_tensor(cols, x):
            v = [torch.as_tensor(c, dtype=x.dtype, device=x.device) for c in cols]
            return torch.stack([v[0], v[1], v[2], torch.zeros_like(v[0]), v[3]], -1)

        def roll_field(axis):
            def f(x):
                q = x.detach().cpu().double().numpy()
                pts = np.stack([q[:, axis] + roll_shift, q[:, 2]], -1)
                along, w, T = (spectral.evaluate(roll[k], roll, pts) for k in ('u', 'w', 'T'))
                zero = np.zeros_like(along)
                return as_tensor((along, zero, w, T) if axis == 0 else (zero, along, w, T), x)
            return f

        def square(x):
            q = x.detach().cpu().double().numpy().copy()
            q[:, :2] += sq_shift
            return as_tensor([spectral.evaluate(sq[k], sq, q) for k in ('u', 'v', 'w', 'T')], x)
        return {'roll_y': roll_field(0), 'roll_x': roll_field(1), 'square': square}

    def _fv_references(self, param):
        out = {}
        for pat in PATTERNS:
            ref = rb3d_reference(float(param), pat, Pr=self.Pr, L=self.L, N=self.ref_grid, Nz=self.ref_grid)
            f = interpolator(ref)

            def g(x, f=f):
                v = torch.as_tensor(f(x.detach().cpu().numpy()), dtype=x.dtype, device=x.device)
                return torch.stack([v[:, 0], v[:, 1], v[:, 2], torch.zeros_like(v[:, 0]), v[:, 3]], -1)
            out[pat] = g
        return out

    def refine_field(self, mean_at, param, x_eval, N: int = 32, Nz: int = 32):
        """Refinement: Newton–Krylov solve of the steady equations from BRAID's branch mean."""
        xs = np.arange(N) * self.L / N
        zc = (np.arange(Nz) + 0.5) / Nz
        G = np.stack(np.meshgrid(xs, xs, zc, indexing='ij'), -1).reshape(-1, 3)
        with torch.no_grad():
            m = mean_at(torch.as_tensor(G, dtype=torch.get_default_dtype())).double().numpy()
        m = m.reshape(N, N, Nz, -1)
        init = {'u': m[..., 0], 'v': m[..., 1], 'w': m[..., 2], 'T': m[..., 4]}
        s = solve_rb3d_steady(Ra=float(param), Pr=self.Pr, L=self.L, N=N, Nz=Nz, pattern=None,
                              init=init, T_final=0.1, newton=True,
                              symmetry=self._symmetry_of(m))
        f = interpolator({k: s[k] for k in ('x', 'z', 'u', 'v', 'w', 'T')} | {'L': self.L})
        out = torch.as_tensor(f(x_eval.detach().cpu().numpy()), dtype=x_eval.dtype)
        info = {'solver': f'fv {N}^2x{Nz}', 'steps': s['steps'], 'rate': s['rate'],
                'converged': s['converged']}
        return out, info

    @staticmethod
    def _symmetry_of(m):
        """'square' if the mean varies in both x and y, else 'roll' (mirror symmetries only)."""
        w = m[..., m.shape[2] // 2, 2]
        vx, vy = np.abs(np.diff(w, axis=0)).mean(), np.abs(np.diff(w, axis=1)).mean()
        return 'square' if min(vx, vy) > 0.3 * max(vx, vy) else 'roll'

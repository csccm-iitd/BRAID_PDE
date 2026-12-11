"""Steady 3D Rayleigh–Bénard states by pseudo-time marching (evaluation references only).

Boussinesq equations in perturbation form on [0, L] × [0, L] × [0, 1], periodic in x and y,
no-slip and fixed temperature at z = 0, 1 (the same equations as the 2D problem):

    ∂t u + (u·∇)u = −∇p + Pr ∇²u + Pr Ra T ẑ,    ∇·u = 0,    ∂t T + (u·∇)T = w + ∇²T.

Discretisation. Fourier pseudo-spectral in x and y (2/3-rule dealiasing of the advection
terms), second-order finite differences on a staggered grid in z: u, v, p and T at cell
centres, w on cell faces, so w = 0 holds exactly on the walls and the pressure has no
checkerboard mode. The wall conditions u = v = T = 0 enter through quadratic ghost values.

Time stepping. Forward Euler with a Chorin projection. Diffusion is explicit on purpose:
at a fixed point the discrete steady equations then hold exactly, with ∇·u = 0 to solver
precision (an implicit-diffusion split leaves an O(dt) error at the walls in the steady
state). Pattern symmetries can be imposed during the march, which is how the square cell
is computed: within its symmetry subspace the roll instabilities that destroy it in a
free simulation are absent.

    sol = solve_rb3d_steady(Ra=5000, pattern='square')
    sol['u'], sol['v'], sol['w'], sol['T']       # [N, N, Nz] at cell centres
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

PATTERNS = ('roll_y', 'roll_x', 'square')


class Grid3D:
    """Periodic Fourier grid in (x, y), staggered finite-difference grid in z."""

    def __init__(self, L: float = 2.0, N: int = 32, Nz: int = 32, Ly: float | None = None,
                 Ny: int | None = None):
        self.L, self.N, self.Nz = float(L), int(N), int(Nz)
        self.Ly, self.Ny = float(Ly or L), int(Ny or N)
        self.dz = 1.0 / Nz
        self.x = np.arange(N) * L / N
        self.y = np.arange(self.Ny) * self.Ly / self.Ny
        self.zc = (np.arange(Nz) + 0.5) * self.dz                  # cell centres
        self.zf = np.arange(Nz + 1) * self.dz                      # cell faces (walls included)
        k = 2 * math.pi / L * np.fft.fftfreq(N, 1.0 / N)
        ky = 2 * math.pi / self.Ly * np.arange(self.Ny // 2 + 1)
        self.kx, self.ky = k[:, None, None], ky[None, :, None]
        self.k2 = self.kx ** 2 + self.ky ** 2
        ix = np.abs(np.fft.fftfreq(N, 1.0 / N))[:, None, None]
        iy = np.arange(self.Ny // 2 + 1)[None, :, None]
        self.dealias = ((ix < N / 3) & (iy < self.Ny / 3)).astype(float)
        nyq = (ix == N // 2) | (iy == self.Ny // 2)
        self.keep = (~nyq).astype(float)                          # Nyquist modes are not carried
        self.ikx = np.where(nyq, 0.0, 1j * self.kx)               # odd derivatives drop Nyquist
        self.iky = np.where(nyq, 0.0, 1j * self.ky)
        self._poisson_inverse()

    # --- horizontal transforms (axes 0, 1) -------------------------------------------
    def fwd(self, f):
        return np.fft.rfft2(f, axes=(0, 1))

    def inv(self, F):
        return np.fft.irfft2(F, s=(self.N, self.Ny), axes=(0, 1))

    # --- vertical operators -----------------------------------------------------------
    @staticmethod
    def _ghosts(f):
        """Pad a centre field with quadratic ghost values for f = 0 on both walls."""
        lo = -2.0 * f[..., :1] + f[..., 1:2] / 3.0
        hi = -2.0 * f[..., -1:] + f[..., -2:-1] / 3.0
        return np.concatenate([lo, f, hi], -1)

    def dz_c(self, f):
        g = self._ghosts(f)
        return (g[..., 2:] - g[..., :-2]) / (2 * self.dz)

    def dzz_c(self, f):
        g = self._ghosts(f)
        return (g[..., 2:] - 2 * f + g[..., :-2]) / self.dz ** 2

    def dz_f(self, w):
        """∂z of a face field (walls included) at interior faces."""
        return (w[..., 2:] - w[..., :-2]) / (2 * self.dz)

    def dzz_f(self, w):
        return (w[..., 2:] - 2 * w[..., 1:-1] + w[..., :-2]) / self.dz ** 2

    @staticmethod
    def c2f(f):
        """Centre → interior faces."""
        return 0.5 * (f[..., 1:] + f[..., :-1])

    @staticmethod
    def f2c(w):
        """Faces (walls included) → centres."""
        return 0.5 * (w[..., 1:] + w[..., :-1])

    @staticmethod
    def pad_walls(wi):
        z = np.zeros(wi.shape[:-1] + (1,), dtype=wi.dtype)
        return np.concatenate([z, wi, z], -1)

    # --- projection --------------------------------------------------------------------
    def _poisson_inverse(self):
        """(D G)^-1 per horizontal mode: −k² + Neumann second difference in z."""
        Nz, dz = self.Nz, self.dz
        D2 = np.zeros((Nz, Nz))
        for j in range(Nz):
            if j > 0:
                D2[j, j - 1] += 1.0
                D2[j, j] -= 1.0
            if j < Nz - 1:
                D2[j, j + 1] += 1.0
                D2[j, j] -= 1.0
        D2 /= dz ** 2
        k2 = (np.abs(self.ikx) ** 2 + np.abs(self.iky) ** 2)[..., 0]   # exactly D∘G horizontally
        A = D2[None, None] - k2[..., None, None] * np.eye(Nz)
        flat = k2 == 0                            # mean mode and Nyquist-only modes: singular
        A[flat] = np.eye(Nz)                      # placeholder, replaced below
        self.Ainv = np.linalg.inv(A)
        self.Ainv[flat] = np.linalg.pinv(D2)      # zero-mean pressure for those modes

    def divergence(self, U, V, Wi):
        W = self.pad_walls(Wi)
        return self.ikx * U + self.iky * V + (W[..., 1:] - W[..., :-1]) / self.dz

    def project(self, U, V, Wi):
        """Remove the gradient part; returns the projected fields and φ (dt absorbed)."""
        phi = np.einsum('abij,abj->abi', self.Ainv, self.divergence(U, V, Wi))
        U = U - self.ikx * phi
        V = V - self.iky * phi
        Wi = Wi - (phi[..., 1:] - phi[..., :-1]) / self.dz
        return U, V, Wi, phi


def _initial(g: Grid3D, pattern: str, amp_w: float, amp_T: float):
    X, Y = np.meshgrid(g.x, g.y, indexing='ij')
    X, Y = X[..., None], Y[..., None]
    k = 2 * math.pi / g.L
    zc, zf = g.zc[None, None], g.zf[None, None, 1:-1]
    if pattern == 'roll_y':                       # varies in x, invariant along y
        u = -amp_w * (math.pi / k) * np.sin(k * X) * np.cos(math.pi * zc)
        v = 0.0 * u
        w = amp_w * np.cos(k * X) * np.sin(math.pi * zf)
        T = amp_T * np.cos(k * X) * np.sin(math.pi * zc)
    elif pattern == 'roll_x':                     # varies in y, invariant along x
        v = -amp_w * (math.pi / k) * np.sin(k * Y) * np.cos(math.pi * zc)
        u = 0.0 * v
        w = amp_w * np.cos(k * Y) * np.sin(math.pi * zf)
        T = amp_T * np.cos(k * Y) * np.sin(math.pi * zc)
    elif pattern == 'square':                     # cos(kx) cos(ky) cell
        a = amp_w * math.pi / (2 * k)
        u = -a * np.sin(k * X) * np.cos(k * Y) * np.cos(math.pi * zc)
        v = -a * np.cos(k * X) * np.sin(k * Y) * np.cos(math.pi * zc)
        w = amp_w * np.cos(k * X) * np.cos(k * Y) * np.sin(math.pi * zf)
        T = amp_T * np.cos(k * X) * np.cos(k * Y) * np.sin(math.pi * zc)
    else:
        raise ValueError(f'unknown pattern {pattern!r}; choose from {PATTERNS}')
    return u, v, w, T


def _symmetrise(u, v, w, T, pattern: str):
    """Impose the pattern's symmetries (physical space, x/y on axes 0/1)."""
    def refl(f, axis):                            # f(−x) on the periodic grid
        return np.roll(np.flip(f, axis), 1, axis)
    # mirror symmetries x → −x and y → −y (u odd in x, v odd in y)
    u = 0.5 * (u - refl(u, 0))
    v, w, T = (0.5 * (f + refl(f, 0)) for f in (v, w, T))
    v = 0.5 * (v - refl(v, 1))
    u, w, T = (0.5 * (f + refl(f, 1)) for f in (u, w, T))
    if pattern == 'square':                       # x ↔ y exchange
        u, v = 0.5 * (u + v.transpose(1, 0, 2)), 0.5 * (v + u.transpose(1, 0, 2))
        w, T = 0.5 * (w + w.transpose(1, 0, 2)), 0.5 * (T + T.transpose(1, 0, 2))
    return u, v, w, T


def _tendency(g: Grid3D, state, Ra: float, Pr: float):
    """Right-hand sides (before projection) for the spectral state (U, V, W interior, T)."""
    U, V, Wi, Th = state
    u, v, wi, T = g.inv(U), g.inv(V), g.inv(Wi), g.inv(Th)
    W = g.pad_walls(Wi)
    wc, uf, vf = g.f2c(g.pad_walls(wi)), g.c2f(u), g.c2f(v)
    dx = {n: g.inv(g.ikx * F) for n, F in (('u', U), ('v', V), ('w', Wi), ('T', Th))}
    dy = {n: g.inv(g.iky * F) for n, F in (('u', U), ('v', V), ('w', Wi), ('T', Th))}
    adv_u = u * dx['u'] + v * dy['u'] + wc * g.dz_c(u)
    adv_v = u * dx['v'] + v * dy['v'] + wc * g.dz_c(v)
    adv_w = uf * dx['w'] + vf * dy['w'] + wi * g.dz_f(g.pad_walls(wi))
    adv_T = u * dx['T'] + v * dy['T'] + wc * g.dz_c(T)
    Fu = -g.dealias * g.fwd(adv_u) + Pr * (-g.k2 * U + g.dzz_c(U))
    Fv = -g.dealias * g.fwd(adv_v) + Pr * (-g.k2 * V + g.dzz_c(V))
    Fw = -g.dealias * g.fwd(adv_w) + Pr * (-g.k2 * Wi + g.dzz_f(W)) + Pr * Ra * g.c2f(Th)
    FT = -g.dealias * g.fwd(adv_T) + g.f2c(W) + (-g.k2 * Th + g.dzz_c(Th))
    return Fu, Fv, Fw, FT


def _euler(g: Grid3D, state, dt: float, Ra: float, Pr: float):
    """One projected forward-Euler step; returns the new state and the pressure potential."""
    U, V, Wi, Th = state
    Fu, Fv, Fw, FT = _tendency(g, state, Ra, Pr)
    U1, V1, W1, phi = g.project(U + dt * Fu, V + dt * Fv, Wi + dt * Fw)
    return (U1 * g.keep, V1 * g.keep, W1 * g.keep, (Th + dt * FT) * g.keep), phi


def newton_steady(g: Grid3D, state, Ra: float, Pr: float, dt: float, tau: float = 0.05,
                  f_rtol: float = 1e-9, maxiter: int = 30, verbose: bool = False,
                  symmetry: str | None = None):
    """Steady state nearest to `state` by Newton–Krylov on the time-stepper map.

    Solves G(q) = Φ_τ(q) − q = 0, with Φ_τ the projected time stepper over a short time τ
    (Tuckerman's method: the stepper preconditions the linear solves). Unlike time
    marching, this converges to unstable steady states too, so a branch whose steady state
    is unstable (e.g. a wide roll prone to the Eckhaus instability) is kept. `symmetry`
    ('roll' or 'square') projects every iterate onto that pattern's mirror symmetries,
    which removes the translation null modes of the Newton matrix.
    """
    from scipy.optimize import newton_krylov
    n = int(round(tau / dt))
    shapes = [a.shape for a in state]

    def pack(st):
        return np.concatenate([g.inv(a).ravel() for a in st])

    def unpack(q):
        out, i = [], 0
        for shp in shapes:
            real = (shp[0], g.Ny, shp[2])
            m = int(np.prod(real))
            out.append(g.fwd(q[i:i + m].reshape(real)) * g.keep)
            i += m
        return tuple(out)

    def sym(st):
        if symmetry is None:
            return st
        return tuple(g.fwd(f) * g.keep for f in _symmetrise(*(g.inv(a) for a in st), symmetry))

    def G(q):
        st = sym(unpack(q))
        U, V, Wi, _ = g.project(*st[:3])
        st = (U, V, Wi, st[3])
        for _ in range(n):
            st, _ = _euler(g, st, dt, Ra, Pr)
        return pack(st) - q

    q0 = pack(sym(state))
    scale = float(np.abs(q0).max())
    q = newton_krylov(G, q0, method='lgmres', f_tol=f_rtol * scale * tau, maxiter=maxiter,
                      verbose=verbose)
    st = sym(unpack(q))
    U, V, Wi, _ = g.project(*st[:3])
    st = (U, V, Wi, st[3])
    _, phi = _euler(g, st, dt, Ra, Pr)
    rate = float(np.abs(G(q)).max()) / tau / scale
    return st, phi, rate


def solve_rb3d_steady(Ra: float = 5000.0, Pr: float = 1.0, L: float = 2.0, pattern: str | None = 'square',
                      N: int = 32, Nz: int = 32, amp_w: float = 5.0, amp_T: float = 0.2,
                      T_final: float = 20.0, dt: float | None = None, tol: float = 1e-9,
                      symmetrise_every: int = 25, report_every: int = 5000,
                      verbose: bool = False, Ly: float | None = None, Ny: int | None = None,
                      init: dict | None = None, newton: bool = False,
                      symmetry: str | None = None) -> dict:
    """March to a steady state; returns fields at cell centres.

    Starts from the pattern's linear mode, or from `init` (u, v, w, T at the cell centres
    of this grid, e.g. a BRAID mean: refinement) with pattern=None. Symmetries are imposed
    only for a named pattern. A box with Ny = 2 and y-invariant fields is the 2D problem.
    Convergence is declared when max |∂t q| / max |q| < tol over all fields q. With
    newton=True the march (T_final, keep it short) only smooths the start, and a
    Newton–Krylov solve (newton_steady) finds the nearest steady state, stable or not.
    """
    g = Grid3D(L, N, Nz, Ly, Ny)
    if dt is None:
        lam = Pr * ((math.pi * N / L) ** 2 + (math.pi * g.Ny / g.Ly) ** 2 + 16.0 / (3.0 * g.dz ** 2))
        dt = 1.6 / lam
    if init is not None:
        u, v, T = (np.asarray(init[k], dtype=float) for k in ('u', 'v', 'T'))
        w = g.c2f(np.asarray(init['w'], dtype=float))
    else:
        u, v, w, T = _initial(g, pattern, amp_w, amp_T)
    if pattern is None:
        symmetrise_every = 0
    else:
        u, v, w, T = _symmetrise(u, v, w, T, pattern)
    U, V, Wi, Th = (g.fwd(f) * g.keep for f in (u, v, w, T))
    U, V, Wi, _ = g.project(U, V, Wi)
    steps, t0, rate = int(round(T_final / dt)), time.perf_counter(), np.inf
    for step in range(steps):
        (U1, V1, W1, T1), phi = _euler(g, (U, V, Wi, Th), dt, Ra, Pr)
        if step % 200 == 0 or step == steps - 1:
            num = max(np.abs(a - b).max() for a, b in ((U1, U), (V1, V), (W1, Wi), (T1, Th)))
            den = max(np.abs(F).max() for F in (U1, V1, W1, T1))
            rate = num / dt / max(den, 1e-30)
        U, V, Wi, Th = U1, V1, W1, T1
        if symmetrise_every and step % symmetrise_every == 0:
            fs = _symmetrise(g.inv(U), g.inv(V), g.inv(Wi), g.inv(Th), pattern)
            U, V, Wi, Th = (g.fwd(f) for f in fs)
        if verbose and step % report_every == 0:
            print(f'  step {step:6d}  t {step * dt:6.2f}  rate {rate:.2e}  '
                  f'max|w| {np.abs(g.inv(Wi)).max():.3f}  ({time.perf_counter() - t0:.0f}s)')
        if rate < tol:
            break
    if newton and rate >= tol:
        (U, V, Wi, Th), phi, rate = newton_steady(g, (U, V, Wi, Th), Ra, Pr, dt, verbose=verbose,
                                                  symmetry=symmetry)
        step += 1
    p = g.inv(phi) / dt
    w_full = g.pad_walls(g.inv(Wi))
    return {'x': g.x, 'y': g.y, 'z': g.zc, 'zf': g.zf,
            'u': g.inv(U), 'v': g.inv(V), 'w': g.f2c(w_full), 'w_faces': w_full, 'p': p,
            'T': g.inv(Th), 'Ra': Ra, 'Pr': Pr, 'L': L, 'pattern': pattern,
            'steps': step + 1, 'dt': dt, 'rate': float(rate), 'converged': bool(rate < tol),
            'grid': g}


def _cache_path(Ra, Pr, L, pattern, N, Nz):
    root = os.environ.get('BRAID_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'braid'))
    return os.path.join(root, 'rb3d', f'{pattern}_Ra{Ra:g}_Pr{Pr:g}_L{L:g}_N{N}_Nz{Nz}.npz')


def rb3d_reference(Ra: float, pattern: str, Pr: float = 1.0, L: float = 2.0, N: int = 32,
                   Nz: int = 32) -> dict:
    """Steady state for one pattern, computed once and cached on disk (BRAID_CACHE)."""
    path = _cache_path(Ra, Pr, L, pattern, N, Nz)
    if os.path.exists(path):
        return dict(np.load(path))
    s = solve_rb3d_steady(Ra=Ra, Pr=Pr, L=L, pattern=pattern, N=N, Nz=Nz)
    if not s['converged']:
        raise RuntimeError(f'{pattern} at Ra={Ra:g} did not converge (rate {s["rate"]:.1e})')
    out = {k: s[k] for k in ('x', 'z', 'u', 'v', 'w', 'p', 'T')}
    out.update(Ra=Ra, Pr=Pr, L=L, rate=s['rate'])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def interpolator(ref: dict, fields=('u', 'v', 'w', 'T')):
    """Cubic interpolation of a reference to arbitrary points [M, 3] -> [M, len(fields)].

    Periodic in x and y; the wall values (zero for every perturbation field) close z.
    """
    from scipy.interpolate import RegularGridInterpolator
    x, z, L = ref['x'], ref['z'], float(ref['L'])
    xs = np.concatenate([x[-3:] - L, x, x[:3] + L])                     # periodic padding
    zs = np.concatenate([[0.0], z, [1.0]])
    interps = []
    for f in fields:
        a = np.asarray(ref[f])
        a = np.concatenate([a[-3:], a, a[:3]], 0)
        a = np.concatenate([a[:, -3:], a, a[:, :3]], 1)
        pad = np.zeros(a.shape[:2] + (1,))
        a = np.concatenate([pad, a, pad], 2)
        interps.append(RegularGridInterpolator((xs, xs, zs), a, method='cubic'))

    def f(pts):
        q = np.asarray(pts, dtype=float).copy()
        q[:, :2] = np.mod(q[:, :2], L)
        return np.stack([g(q) for g in interps], -1)
    return f

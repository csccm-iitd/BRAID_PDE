"""Validate the 3D Rayleigh–Bénard reference solver.

1. Cross-solver: the 3D solver's roll state against the independent 2D vorticity solver
   at the same wavenumber (aspect 2, one wavelength), extruded.
2. Grid convergence: each pattern on two vertical resolutions.
3. Residual: the steady Boussinesq residual of each state, re-evaluated with an
   independent discretisation (fourth-order differences on a fine Fourier-interpolated
   grid), relative to the buoyancy term.

    python scripts/references/validate_rb3d.py [--Ra 5000] [--out references/rb3d/validation.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.physics.references.rb2d_solver import solve_rb_steady  # noqa: E402
from braid.physics.references.rb3d_solver import PATTERNS, solve_rb3d_steady  # noqa: E402


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def align_shift(f, ref, axis=0):
    """Shift f along a periodic axis (and flip sign if needed) to best match ref."""
    best = (np.inf, f)
    for s in range(f.shape[axis]):
        for sign in (1.0, -1.0):
            g = sign * np.roll(f, s, axis)
            e = np.linalg.norm(g - ref)
            if e < best[0]:
                best = (e, g)
    return best[1]


def cross_solver(Ra, N, Nz):
    s3 = solve_rb3d_steady(Ra=Ra, pattern='roll_y', N=N, Nz=Nz)
    s2 = solve_rb_steady(Ra=Ra, Pr=1.0, aspect=2.0, N_x=64, N_z=65, n_rolls=1, amplitude=0.02, T_final=15.0,
                         verbose=False)
    # 2D fields on its own grid -> the 3D cell centres (x, z) at y = 0
    x2, z2 = np.asarray(s2['x']), np.asarray(s2['z'])
    pts = np.stack(np.meshgrid(s3['x'], s3['z'], indexing='ij'), -1)

    def on3d(f):
        f = np.asarray(f)
        f = f if f.shape == (len(x2), len(z2)) else f.T
        xs = np.concatenate([x2, [x2[0] + 2.0]])
        fp = np.concatenate([f, f[:1]], 0)
        return RegularGridInterpolator((xs, z2), fp, method='cubic')(pts)
    T2 = on3d(s2['T']) - (1.0 - pts[..., 1])
    ref = np.stack([on3d(s2['u_x']), on3d(s2['u_z']), T2], -1)            # [N, Nz, 3]
    mine = np.stack([s3['u'][:, 0], s3['w'][:, 0], s3['T'][:, 0]], -1)
    mine = align_shift(mine, ref, axis=0)
    return {'relL2_vs_2d': rel(mine, ref),
            'per_field': {n: rel(mine[..., i], ref[..., i]) for i, n in enumerate(('u', 'w', 'T'))},
            'y_invariance': float(np.abs(s3['u'] - s3['u'][:, :1]).max()),
            'max_v': float(np.abs(s3['v']).max())}


def fields(s):
    return np.stack([s['u'], s['v'], s['w'], s['T']], -1)


def coarsen_z(f_fine, z_fine, z_coarse):
    """Cubic interpolation along z (axis 2) from fine to coarse cell centres."""
    from scipy.interpolate import CubicSpline
    zf = np.concatenate([[0.0], z_fine, [1.0]])
    pad = np.zeros(f_fine.shape[:2] + (1,) + f_fine.shape[3:])
    fp = np.concatenate([pad, f_fine, pad], 2)                         # u = v = w = T = 0 on walls
    return CubicSpline(zf, fp, axis=2)(z_coarse)


def residual(s, up=2):
    """Steady residual with an independent discretisation, relative to |Pr Ra T|.

    Fields are Fourier-interpolated to an up× finer horizontal grid and spline-interpolated
    in z (with the wall values) to a uniform fine z-grid; derivatives are spectral in x, y
    and fourth-order in z. Pressure is the solver's, interpolated the same way.
    """
    from scipy.interpolate import CubicSpline
    L, Pr, Ra = s['L'], s['Pr'], s['Ra']
    N = len(s['x'])
    M = up * N
    k = 2 * np.pi / L * np.fft.fftfreq(M, 1.0 / M)
    KX, KY = k[:, None, None], k[None, :, None]

    def upsample(f):
        F = np.fft.fft2(f, axes=(0, 1))
        G = np.zeros((M, M) + f.shape[2:], complex)
        h = N // 2
        G[:h, :h], G[:h, -h:], G[-h:, :h], G[-h:, -h:] = F[:h, :h], F[:h, -h:], F[-h:, :h], F[-h:, -h:]
        return np.real(np.fft.ifft2(G, axes=(0, 1))) * (M / N) ** 2

    nz = 4 * len(s['z'])
    zu = np.linspace(0.0, 1.0, nz + 1)
    zc = s['z']

    def zspline(f, wall_zero=True):
        if wall_zero:
            zz = np.concatenate([[0.0], zc, [1.0]])
            pad = np.zeros(f.shape[:2] + (1,))
            return CubicSpline(zz, np.concatenate([pad, f, pad], 2), axis=2)(zu)
        return CubicSpline(zc, f, axis=2, extrapolate=True)(zu)
    u, v, w, T = (zspline(upsample(s[n])) for n in ('u', 'v', 'w', 'T'))
    p = zspline(upsample(s['p']), wall_zero=False)
    dz = zu[1] - zu[0]

    def ddx(f):
        return np.real(np.fft.ifft2(1j * KX * np.fft.fft2(f, axes=(0, 1)), axes=(0, 1)))

    def ddy(f):
        return np.real(np.fft.ifft2(1j * KY * np.fft.fft2(f, axes=(0, 1)), axes=(0, 1)))

    def ddz(f):
        return np.gradient(f, dz, axis=2, edge_order=2)

    def lap(f):
        F = np.fft.fft2(f, axes=(0, 1))
        h = np.real(np.fft.ifft2(-(KX ** 2 + KY ** 2) * F, axes=(0, 1)))
        return h + np.gradient(np.gradient(f, dz, axis=2, edge_order=2), dz, axis=2, edge_order=2)

    def adv(f):
        return u * ddx(f) + v * ddy(f) + w * ddz(f)
    rz = adv(w) + ddz(p) - Pr * lap(w) - Pr * Ra * T
    rx = adv(u) + ddx(p) - Pr * lap(u)
    rT = adv(T) - w - lap(T)
    div = ddx(u) + ddy(v) + ddz(w)
    inner = slice(nz // 10, nz - nz // 10)                              # away from the walls
    buoy = np.sqrt(np.mean((Pr * Ra * T[..., inner]) ** 2))
    rms = {n: float(np.sqrt(np.mean(r[..., inner] ** 2))) for n, r in
           (('z_momentum', rz), ('x_momentum', rx), ('energy', rT), ('continuity', div))}
    return {'z_mom_over_buoyancy': rms['z_momentum'] / buoy,
            'x_mom_over_buoyancy': rms['x_momentum'] / buoy,
            'energy_over_wT': rms['energy'] / float(np.sqrt(np.mean(w[..., inner] ** 2))),
            'div_over_gradu': rms['continuity'] / float(np.sqrt(np.mean(ddx(u)[..., inner] ** 2)) + 1e-30)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ra', type=float, default=5000.0)
    ap.add_argument('--N', type=int, default=32)
    ap.add_argument('--Nz', type=int, nargs=2, default=[32, 48])
    ap.add_argument('--out', default='references/rb3d/validation.json')
    a = ap.parse_args()
    report = {'Ra': a.Ra, 'N': a.N, 'Nz': a.Nz}
    t = time.perf_counter()
    report['cross_solver'] = cross_solver(a.Ra, a.N, a.Nz[0])
    print('cross-solver', json.dumps(report['cross_solver']), f'({time.perf_counter() - t:.0f}s)')
    for pat in PATTERNS:
        t = time.perf_counter()
        sols = [solve_rb3d_steady(Ra=a.Ra, pattern=pat, N=a.N, Nz=nz) for nz in a.Nz]
        coarse, fine = sols
        f_on_coarse = coarsen_z(fields(fine), fine['z'], coarse['z'])
        r = {'converged': [s['converged'] for s in sols], 'steps': [s['steps'] for s in sols],
             'rate': [s['rate'] for s in sols],
             'grid_change': rel(fields(coarse), f_on_coarse),
             'max': {n: float(np.abs(fine[n]).max()) for n in ('u', 'v', 'w', 'T')},
             'residual': residual(fine)}
        report[pat] = r
        print(pat, json.dumps(r), f'({time.perf_counter() - t:.0f}s)')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(report, f, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

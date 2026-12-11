"""Steady 3D Rayleigh–Bénard square cell with Dedalus (v3): the RB 3D 'square' reference.

Same equations and conventions as dedalus_rb2d.py, on [0, L]² × [0, 1], periodic in x and
y: RealFourier(x) × RealFourier(y) × ChebyshevT(z), tau formulation, Newton (NLBVP). The
square cell is unstable to rolls, which time stepping would follow; Newton converges to
it directly. After every Newton step the state is projected onto the cell's symmetry
group (mirrors in x and y, and x ↔ y exchange), which removes the two translation null
modes. Rolls need no 3D solve: a 2D steady roll is an exact 3D steady state, so roll_x and
roll_y are the Dedalus 2D roll at k = 2π/L, extruded (see braid/physics/rayleigh_benard_3d.py).

    micromamba run -n dedalus python scripts/references/dedalus_rb3d.py --Ra 5000 --guess GUESS.npz
GUESS.npz: x, z, u, v, w, T on a cell-centred grid (e.g. braid's finite-volume square state).
"""
import argparse
import json
import os

import numpy as np


def solve(Ra, L, Pr=1.0, N=16, Nz=24, tol=1e-12, guess=None, verbose=True):
    import dedalus.public as d3
    from scipy.interpolate import RegularGridInterpolator
    coords = d3.CartesianCoordinates('x', 'y', 'z')
    dist = d3.Distributor(coords, dtype=np.float64)
    xb = d3.RealFourier(coords['x'], size=N, bounds=(0, L), dealias=3 / 2)
    yb = d3.RealFourier(coords['y'], size=N, bounds=(0, L), dealias=3 / 2)
    zb = d3.ChebyshevT(coords['z'], size=Nz, bounds=(0, 1), dealias=3 / 2)
    bases = (xb, yb, zb)
    p = dist.Field(name='p', bases=bases)
    th = dist.Field(name='th', bases=bases)
    u = dist.VectorField(coords, name='u', bases=bases)
    tau_p = dist.Field(name='tau_p')
    tau_t1 = dist.Field(name='tau_t1', bases=(xb, yb))
    tau_t2 = dist.Field(name='tau_t2', bases=(xb, yb))
    tau_u1 = dist.VectorField(coords, name='tau_u1', bases=(xb, yb))
    tau_u2 = dist.VectorField(coords, name='tau_u2', bases=(xb, yb))
    x, y, z = dist.local_grids(xb, yb, zb)
    ex, ey, ez = coords.unit_vector_fields(dist)
    lift_basis = zb.derivative_basis(1)

    def lift(A):
        return d3.Lift(A, lift_basis, -1)
    grad_u = d3.grad(u) + ez * lift(tau_u1)
    grad_t = d3.grad(th) + ez * lift(tau_t1)
    ns = dict(locals())
    problem = d3.NLBVP([p, th, u, tau_p, tau_t1, tau_t2, tau_u1, tau_u2], namespace=ns)
    problem.add_equation("trace(grad_u) + tau_p = 0")
    problem.add_equation("- div(grad_t) - ez@u + lift(tau_t2) = - u@grad(th)")
    problem.add_equation("- Pr*div(grad_u) + grad(p) - Pr*Ra*th*ez + lift(tau_u2) = - u@grad(u)")
    problem.add_equation("th(z=0) = 0")
    problem.add_equation("th(z=1) = 0")
    problem.add_equation("u(z=0) = 0")
    problem.add_equation("u(z=1) = 0")
    problem.add_equation("integ(p) = 0")
    solver = problem.build_solver()

    X, Y, Z = np.broadcast_arrays(x, y, z)
    q = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    gx, gz = guess['x'], guess['z']
    xs = np.concatenate([gx - L, gx, gx + L])
    zs = np.concatenate([[0.0], gz, [1.0]])

    def interp(a):
        a = np.concatenate([a] * 3, 0)
        a = np.concatenate([a] * 3, 1)
        pad = np.zeros(a.shape[:2] + (1,))
        a = np.concatenate([pad, a, pad], 2)
        return RegularGridInterpolator((xs, xs, zs), a, method='linear')(q).reshape(X.shape)
    th['g'] = interp(guess['T'])
    u['g'][0], u['g'][1], u['g'][2] = interp(guess['u']), interp(guess['v']), interp(guess['w'])

    def refl(a, axis):
        return np.roll(np.flip(a, axis), 1, axis)

    def symmetrise():
        for f in (th, p, u):
            f.change_scales(1)
        ug = np.copy(u['g'])
        uu, vv, ww = ug[0], ug[1], ug[2]
        uu = 0.5 * (uu - refl(uu, 0))
        vv, ww2 = 0.5 * (vv + refl(vv, 0)), 0.5 * (ww + refl(ww, 0))
        vv = 0.5 * (vv - refl(vv, 1))
        uu, ww2 = 0.5 * (uu + refl(uu, 1)), 0.5 * (ww2 + refl(ww2, 1))
        uu, vv = 0.5 * (uu + vv.transpose(1, 0, 2)), 0.5 * (vv + uu.transpose(1, 0, 2))
        ww2 = 0.5 * (ww2 + ww2.transpose(1, 0, 2))
        u['g'][0], u['g'][1], u['g'][2] = uu, vv, ww2
        for f in (th, p):
            a = f['g']
            a = 0.5 * (a + refl(a, 0))
            a = 0.5 * (a + refl(a, 1))
            f['g'] = 0.5 * (a + a.transpose(1, 0, 2))

    def state():
        for f in (th, u):
            f.change_scales(1)
        return np.concatenate([np.ravel(th['g']), np.ravel(u['g'])])
    symmetrise()
    history, prev = [], state()
    for it in range(30):
        solver.newton_iteration(damping=1.0 if it > 1 else 0.5)
        symmetrise()
        cur = state()
        pert = float(np.linalg.norm(cur - prev) / max(np.linalg.norm(cur), 1e-30))
        prev = cur
        history.append(pert)
        if verbose:
            print(f'  Newton {it:2d}: |δq|/|q| = {pert:.3e}', flush=True)
        if pert < tol:
            break
    Nu = 1.0 + float(np.ravel(d3.Integrate((u @ ez) * th).evaluate()['g'])[0]) / L ** 2
    out = {}
    for f, name in ((th, 'T'), (p, 'p')):
        f.change_scales(1)
        out[name] = np.copy(f['g'])
    u.change_scales(1)
    out['u'], out['v'], out['w'] = (np.copy(u['g'][i]) for i in range(3))
    out.update(x=np.ravel(x), y=np.ravel(y), z=np.ravel(z), Nu=Nu, newton=np.array(history),
               Ra=Ra, L=L, Pr=Pr, N=N, Nz=Nz, converged=bool(history[-1] < tol))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ra', type=float, default=5000.0)
    ap.add_argument('--L', type=float, default=2.0)
    ap.add_argument('--N', type=int, default=16)
    ap.add_argument('--Nz', type=int, default=24)
    ap.add_argument('--guess', required=True)
    ap.add_argument('--out', default='references/rb3d')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = dict(np.load(a.guess))
    s = solve(a.Ra, a.L, N=a.N, Nz=a.Nz, guess=g)
    path = os.path.join(a.out, f'square_Ra{a.Ra:g}_L{a.L:g}_N{a.N}_Nz{a.Nz}.npz')
    np.savez_compressed(path, **s)
    row = dict(Ra=a.Ra, L=a.L, N=a.N, Nz=a.Nz, Nu=s['Nu'], converged=s['converged'],
               max_u=float(np.abs(s['u']).max()), max_w=float(np.abs(s['w']).max()),
               max_T=float(np.abs(s['T']).max()), newton_steps=len(s['newton']))
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()

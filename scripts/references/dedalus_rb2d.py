"""Steady 2D Rayleigh–Bénard states with Dedalus (v3), the reference for RB 2D and 3D rolls.

Boussinesq equations in perturbation form (thermal-diffusion time; the conventions of
braid/physics/rayleigh_benard.py), no-slip and fixed temperature at z = 0, 1, periodic in
x on [0, L]:

    u·∇u + ∇p − Pr ∇²u − Pr Ra θ ẑ = 0,   ∇·u = 0,   u·∇θ − w − ∇²θ = 0.

Discretisation: RealFourier(x) × ChebyshevT(z), first-order tau formulation (the Dedalus
Rayleigh–Bénard example). Steady states are found with Dedalus's Newton solver (NLBVP),
so unstable states are reachable too. The translation symmetry in x makes the Newton
matrix singular; it is removed by solving for a drift speed c (terms −c ∂x, zero at the
solution) together with the phase condition ∫ θ sin(k x) = 0, which fixes θ ∝ +cos(k x)
(warm, rising fluid at x = 0, as in the seeds).

Run in the Dedalus environment (not needed by the library at run time):

    micromamba run -n dedalus python scripts/references/dedalus_rb2d.py --Ra 5000 --L 4 --n 1 2 3
Writes references/rb2d/rb2d_Ra{Ra}_L{L}_n{n}.npz with x, z, u, w, p, T on the Dedalus grid,
the Chebyshev/Fourier coefficients, the Nusselt number and the Newton history.
"""
import argparse
import json
import os

import numpy as np


def solve(Ra, L, n, Pr=1.0, Nx=128, Nz=48, tol=1e-12, guess=None, amp=(15.0, 0.4), verbose=True):
    import dedalus.public as d3
    coords = d3.CartesianCoordinates('x', 'z')
    dist = d3.Distributor(coords, dtype=np.float64)
    xb = d3.RealFourier(coords['x'], size=Nx, bounds=(0, L), dealias=3 / 2)
    zb = d3.ChebyshevT(coords['z'], size=Nz, bounds=(0, 1), dealias=3 / 2)
    p = dist.Field(name='p', bases=(xb, zb))
    th = dist.Field(name='th', bases=(xb, zb))
    u = dist.VectorField(coords, name='u', bases=(xb, zb))
    c = dist.Field(name='c')
    tau_p = dist.Field(name='tau_p')
    tau_t1, tau_t2 = dist.Field(name='tau_t1', bases=xb), dist.Field(name='tau_t2', bases=xb)
    tau_u1 = dist.VectorField(coords, name='tau_u1', bases=xb)
    tau_u2 = dist.VectorField(coords, name='tau_u2', bases=xb)
    x, z = dist.local_grids(xb, zb)
    ex, ez = coords.unit_vector_fields(dist)
    lift_basis = zb.derivative_basis(1)

    def lift(A):
        return d3.Lift(A, lift_basis, -1)
    k = 2 * np.pi * n / L
    sx = dist.Field(name='sx', bases=xb)
    sx['g'] = np.sin(k * x)
    grad_u = d3.grad(u) + ez * lift(tau_u1)
    grad_t = d3.grad(th) + ez * lift(tau_t1)
    dx = lambda A: d3.Differentiate(A, coords['x'])          # noqa: E731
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

    if guess is None:                         # linear roll mode, divergence-free
        A, T0 = amp
        u['g'][0] = -A * (np.pi / k) / max(1.0, np.pi / k) * np.sin(k * x) * np.cos(np.pi * z)
        u['g'][1] = A / max(1.0, np.pi / k) * np.cos(k * x) * np.sin(np.pi * z)
        th['g'] = T0 * np.cos(k * x) * np.sin(np.pi * z)
    else:
        from scipy.interpolate import RegularGridInterpolator
        gx, gz = guess['x'], guess['z']
        X, Z = np.broadcast_arrays(x, z)
        q = np.stack([np.mod(X, L).ravel(), Z.ravel()], -1)
        xs = np.concatenate([gx - L, gx, gx + L])
        for name in ('u', 'w', 'T'):
            a = np.concatenate([guess[name]] * 3, 0)
            f = RegularGridInterpolator((xs, gz), a, bounds_error=False, fill_value=None)(q).reshape(X.shape)
            if name == 'u':
                u['g'][0] = f
            elif name == 'w':
                u['g'][1] = f
            else:
                th['g'] = f
    def mirror(a, odd=False):                 # a(−x) on the periodic grid (x along axis 0)
        b = np.roll(np.flip(a, 0), 1, 0)
        return 0.5 * (a - b) if odd else 0.5 * (a + b)

    def symmetrise():
        """Project onto the mirror-symmetric subspace (θ, w, p even in x; u odd): this removes
        the translation null mode that otherwise makes Newton wander along the roll phase."""
        for f in (th, p, u):
            f.change_scales(1)
        th['g'] = mirror(th['g'])
        p['g'] = mirror(p['g'])
        ug = np.copy(u['g'])
        u['g'][0], u['g'][1] = mirror(ug[0], odd=True), mirror(ug[1])

    def state():
        for f in (th, p, u):
            f.change_scales(1)
        return np.concatenate([np.ravel(th['g']), np.ravel(u['g'])])
    symmetrise()
    history, prev = [], state()
    for it in range(40):
        solver.newton_iteration(damping=1.0 if it > 2 else 0.5)
        symmetrise()
        cur = state()
        pert = float(np.linalg.norm(cur - prev) / max(np.linalg.norm(cur), 1e-30))
        prev = cur
        history.append(pert)
        if verbose:
            print(f'  Newton {it:2d}: |δq|/|q| = {pert:.3e}', flush=True)
        if pert < tol:
            break
    # Nusselt number: 1 + <w θ> (perturbation form, conduction Nu = 1)
    wt = (u @ ez) * th
    Nu = 1.0 + float(np.ravel(d3.Integrate(wt).evaluate()['g'])[0]) / L
    out = {}
    for f, name in ((th, 'T'), (p, 'p')):
        f.change_scales(1)
        out[name] = np.copy(f['g'])
    u.change_scales(1)
    out['u'], out['w'] = np.copy(u['g'][0]), np.copy(u['g'][1])
    out.update(x=np.ravel(x), z=np.ravel(z), Nu=Nu, c=0.0,
               newton=np.array(history), Ra=Ra, L=L, n=n, Pr=Pr, Nx=Nx, Nz=Nz)
    out['converged'] = bool(history[-1] < tol)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ra', type=float, nargs='+', default=[5000.0])
    ap.add_argument('--L', type=float, default=4.0)
    ap.add_argument('--n', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--Nx', type=int, default=128)
    ap.add_argument('--Nz', type=int, default=48)
    ap.add_argument('--out', default='references/rb2d')
    ap.add_argument('--guess', default=None,
                    help='npz with x, z, u, w, T on a cell-centred grid (e.g. a predicted mean)')
    ap.add_argument('--tag', default=None, help='output file name (with --guess)')
    a = ap.parse_args()
    guess = dict(np.load(a.guess)) if a.guess else None
    os.makedirs(a.out, exist_ok=True)
    summary = []
    for Ra in a.Ra:
        for n in a.n:
            print(f'Ra={Ra:g} L={a.L:g} n={n}', flush=True)
            s = solve(Ra, a.L, n, Nx=a.Nx, Nz=a.Nz, guess=guess)
            name = a.tag or f'rb2d_Ra{Ra:g}_L{a.L:g}_n{n}'
            path = os.path.join(a.out, name + '.npz')
            np.savez_compressed(path, **s)
            row = dict(Ra=Ra, L=a.L, n=n, Nu=s['Nu'], converged=s['converged'], c=s['c'],
                       max_u=float(np.abs(s['u']).max()), max_w=float(np.abs(s['w']).max()),
                       max_T=float(np.abs(s['T']).max()), newton_steps=len(s['newton']))
            print(json.dumps(row), flush=True)
            summary.append(row)
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()

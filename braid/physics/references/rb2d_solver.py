"""Steady 2D Rayleigh-Benard reference states (evaluation only; never used in training).

Ported unchanged from the supplementary code: pseudo-time march of the
vorticity-streamfunction-temperature equations from an n-wavelength seed.
"""
import math

import numpy as np

# ─── FD operators (periodic in x, reflection/Dirichlet in z) ───────────────

def _dx(f, dx):
    return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * dx)


def _d2x(f, dx):
    return (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx ** 2


def _dz_central(f, dz):
    """Central first derivative in z; one-sided at walls."""
    out = np.empty_like(f)
    out[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2 * dz)
    out[:, 0]    = (-3 * f[:, 0]  + 4 * f[:, 1]  - f[:, 2])  / (2 * dz)
    out[:, -1]   = ( 3 * f[:, -1] - 4 * f[:, -2] + f[:, -3]) / (2 * dz)
    return out


def _lap_with_interior(f, dx, dz):
    """Laplacian on interior z rows; wall rows are copied unchanged.

    Used for fields where the wall values are set by some explicit rule
    (T via Dirichlet, ω via Thom) and we only need the operator on the
    interior for the time-stepping update.
    """
    out = np.zeros_like(f)
    out[:, 1:-1] = (
        _d2x(f, dx)[:, 1:-1]
        + (f[:, 2:] - 2 * f[:, 1:-1] + f[:, :-2]) / dz ** 2
    )
    return out


def _jacobian(a, b, dx, dz):
    """J(a, b) = (∂_z a)(∂_x b) - (∂_x a)(∂_z b), full grid."""
    az = _dz_central(a, dz)
    bz = _dz_central(b, dz)
    ax = _dx(a, dx)
    bx = _dx(b, dx)
    return az * bx - ax * bz


# ─── Batched tridiagonal solver (Thomas algorithm) ─────────────────────────

def _thomas_batched(a, b, c, d):
    """Solve N batches of M-sized tridiagonal systems.

    Args:
        a: (N, M) lower diag (a[:, 0] unused).
        b: (N, M) main diag.
        c: (N, M) upper diag (c[:, -1] unused).
        d: (N, M) RHS (can be complex).

    Returns:
        x: (N, M) solution (same dtype as d).
    """
    N, M = b.shape
    b_ = b.astype(d.dtype, copy=True)
    d_ = d.copy()
    for j in range(1, M):
        m = a[:, j] / b_[:, j - 1]
        b_[:, j] -= m * c[:, j - 1]
        d_[:, j] -= m * d_[:, j - 1]
    x = np.zeros_like(d_)
    x[:, -1] = d_[:, -1] / b_[:, -1]
    for j in range(M - 2, -1, -1):
        x[:, j] = (d_[:, j] - c[:, j] * x[:, j + 1]) / b_[:, j]
    return x


# ─── Poisson solver via FFT_x + tridiag_z ──────────────────────────────────

def _make_poisson_solver(N_x, N_z, dx, dz):
    """Return a function solving ∇²ψ = -ω with ψ|_{z∈{0,1}}=0, x-periodic.

    The interior system per Fourier mode k is tridiagonal:
        (ψ̂[j+1] - 2 ψ̂[j] + ψ̂[j-1]) / dz² - k² ψ̂[j] = -ω̂[j]
    """
    M = N_z - 2
    k_x = 2.0 * np.pi * np.fft.fftfreq(N_x, d=dx)     # (N_x,)
    k2 = k_x ** 2                                      # (N_x,)
    dz2 = dz ** 2

    diag_per_mode = (-2.0 / dz2 - k2)[:, None] * np.ones((1, M))   # (N_x, M)
    off_per_mode  = np.full((N_x, M), 1.0 / dz2)                    # (N_x, M)

    def solve(omega):
        omega_hat = np.fft.fft(omega, axis=0)          # (N_x, N_z) complex
        rhs = -omega_hat[:, 1:-1]                      # (N_x, M)
        psi_hat_int = _thomas_batched(
            off_per_mode, diag_per_mode, off_per_mode, rhs
        )
        psi_hat = np.zeros_like(omega_hat)
        psi_hat[:, 1:-1] = psi_hat_int
        psi = np.fft.ifft(psi_hat, axis=0).real
        psi[:, 0]  = 0.0
        psi[:, -1] = 0.0
        return psi

    return solve


# ─── Main solver ───────────────────────────────────────────────────────────

def solve_rb_steady(
    Ra: float = 2500.0,
    Pr: float = 1.0,
    aspect: float = 2.0,
    N_x: int = 64,
    N_z: int = 33,
    n_rolls: int = 1,
    amplitude: float = 0.02,
    T_final: float = 40.0,
    dt: float = None,
    report_every: int = 5000,
    converged_tol: float = 1e-6,
    verbose: bool = True,
):
    """Pseudo-time march to a steady n-roll RB state.

    Args:
        Ra, Pr: Rayleigh, Prandtl.
        aspect: L/H, H = 1.
        N_x, N_z: grid. Periodic in x, Dirichlet-in-z walls.
        n_rolls: integer number of rolls to seed.
        amplitude: small perturbation amplitude on the conducting state.
        T_final: pseudo-time horizon.
        dt: step size; if None, chosen as 0.2 · min(dx,dz)² / max(Pr, 1).
        report_every: print progress every this many steps.
        converged_tol: stop early if max |state_t| < converged_tol.

    Returns:
        dict with x, z, psi, omega, T, u_x, u_z, and input parameters.
    """
    dx = aspect / N_x
    dz = 1.0 / (N_z - 1)
    if dt is None:
        dt = 0.2 * min(dx, dz) ** 2 / max(Pr, 1.0)
    n_steps = int(math.ceil(T_final / dt))

    x = np.arange(N_x) * dx
    z = np.linspace(0.0, 1.0, N_z)
    X, Z = np.meshgrid(x, z, indexing='ij')

    # Conducting background + small sinusoidal perturbation
    Tbg = 1.0 - Z
    k_roll = n_rolls * 2.0 * np.pi / aspect
    psi = amplitude * np.sin(k_roll * X) * np.sin(np.pi * Z)
    psi[:, 0] = 0.0
    psi[:, -1] = 0.0

    # ω = -∇²ψ for the seed
    omega = (k_roll ** 2 + np.pi ** 2) * amplitude * np.sin(k_roll * X) * np.sin(np.pi * Z)
    T = Tbg.copy()
    T[:, 0]  = 1.0
    T[:, -1] = 0.0

    poisson = _make_poisson_solver(N_x, N_z, dx, dz)

    if verbose:
        print(f'[RB solve] Ra={Ra:.0f}, Pr={Pr}, aspect={aspect}, '
              f'grid={N_x}x{N_z}, n_rolls={n_rolls}, amplitude={amplitude}')
        print(f'[RB solve] dt={dt:.2e}, n_steps={n_steps}')

    dz2 = dz ** 2
    last_rate = None
    for step in range(n_steps):
        # Recompute ψ from ω (Poisson) + wall ω via Thom's formula
        psi = poisson(omega)
        omega[:, 0]  = -2.0 * psi[:, 1]  / dz2
        omega[:, -1] = -2.0 * psi[:, -2] / dz2

        # RHS: ∂_t ω = Pr ∇²ω + Pr Ra ∂_x T - J(ψ, ω)
        lap_omega = _lap_with_interior(omega, dx, dz)
        dT_dx     = _dx(T, dx)
        J_pw      = _jacobian(psi, omega, dx, dz)
        rhs_omega = Pr * lap_omega + Pr * Ra * dT_dx - J_pw

        # RHS: ∂_t T = ∇²T - J(ψ, T)
        lap_T  = _lap_with_interior(T, dx, dz)
        J_pT   = _jacobian(psi, T, dx, dz)
        rhs_T  = lap_T - J_pT

        # Explicit Euler update on interior rows only
        omega[:, 1:-1] += dt * rhs_omega[:, 1:-1]
        T[:, 1:-1]     += dt * rhs_T[:, 1:-1]
        # (T walls stay clamped; ω walls refreshed next iter)

        if (step + 1) % report_every == 0 or step == n_steps - 1:
            rate = float(np.max(np.abs(rhs_omega[:, 1:-1])))
            rate_T = float(np.max(np.abs(rhs_T[:, 1:-1])))
            max_psi = float(np.abs(psi).max())
            if verbose:
                print(f'  step {step+1:7d}  '
                      f't={(step+1)*dt:6.2f}  '
                      f'max|ψ|={max_psi:.4f}  '
                      f'|ω_t|∞={rate:.2e}  |T_t|∞={rate_T:.2e}')
            if max(rate, rate_T) < converged_tol:
                if verbose:
                    print('  early stop: converged.')
                break
            last_rate = rate

    # Final consistent ψ and velocities
    psi = poisson(omega)
    omega[:, 0]  = -2.0 * psi[:, 1]  / dz2
    omega[:, -1] = -2.0 * psi[:, -2] / dz2
    u_x = _dz_central(psi, dz)
    u_z = -_dx(psi, dx)
    u_x[:, 0] = 0.0; u_x[:, -1] = 0.0
    u_z[:, 0] = 0.0; u_z[:, -1] = 0.0

    if verbose:
        print(f'[RB solve] max|ψ| = {np.abs(psi).max():.4f}, '
              f'max|u_x| = {np.abs(u_x).max():.4f}, '
              f'T(mid) = {T[N_x // 2, N_z // 2]:.4f}')

    return dict(
        x=x, z=z, psi=psi, omega=omega, T=T, u_x=u_x, u_z=u_z,
        Ra=Ra, Pr=Pr, aspect=aspect, n_rolls=n_rolls,
    )


# ─── Smoke test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import os

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..',
                           'results', 'figures')
    os.makedirs(out_dir, exist_ok=True)

    print('\n=== RB pseudo-time test: 1-roll at Ra=2500 ===')
    sol1 = solve_rb_steady(
        Ra=2500.0, n_rolls=1, amplitude=0.02,
        T_final=30.0, report_every=2000,
    )

    print('\n=== RB pseudo-time test: 2-roll at Ra=5000 ===')
    sol2 = solve_rb_steady(
        Ra=5000.0, n_rolls=2, amplitude=0.02,
        T_final=25.0, report_every=2000,
    )

    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.0))
    for row, sol in enumerate((sol1, sol2)):
        Xg, Zg = np.meshgrid(sol['x'], sol['z'], indexing='ij')
        c0 = axes[row, 0].contourf(Xg, Zg, sol['psi'], 20, cmap='RdBu_r')
        axes[row, 0].set_title(
            f"psi  (n={sol['n_rolls']}, Ra={sol['Ra']:.0f})"
        )
        plt.colorbar(c0, ax=axes[row, 0], fraction=0.04)
        c1 = axes[row, 1].contourf(Xg, Zg, sol['T'], 20, cmap='RdBu_r')
        axes[row, 1].set_title('T')
        plt.colorbar(c1, ax=axes[row, 1], fraction=0.04)
        s = 3
        axes[row, 2].quiver(
            Xg[::s, ::s], Zg[::s, ::s],
            sol['u_x'][::s, ::s], sol['u_z'][::s, ::s],
        )
        axes[row, 2].set_title('velocity')
        for ax in axes[row]:
            ax.set_aspect('equal')
            ax.set_xlabel('x'); ax.set_ylabel('z')
    fig.tight_layout()
    fname = os.path.join(out_dir, 'rb_reference_smoke.png')
    fig.savefig(fname, dpi=150)
    print(f'\nsaved {fname}')

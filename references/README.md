# Reference solutions

References are used for evaluation only; no reference field enters training.

| System | Reference | Accuracy check |
|---|---|---|
| Bratu 1D | closed form | exact |
| Bratu 2D | Newton solve, Chebyshev collocation (48²), barycentric evaluation | N = 48 vs 64: ~1e-9 relative |
| Allen–Cahn 1D | `scipy.integrate.solve_bvp`, tol 1e-9, every solution | — |
| Rayleigh–Bénard 2D | **Dedalus v3**, Fourier × Chebyshev, Newton (NLBVP), spectral evaluation | Nusselt numbers below |
| Rayleigh–Bénard 3D rolls | the Dedalus 2D roll at k = π, extruded (a 2D steady roll is an exact 3D steady state) | as RB 2D |
| Rayleigh–Bénard 3D square cell | Dedalus v3, Fourier² × Chebyshev, Newton with the cell's symmetries imposed | resolution check |

## Rayleigh–Bénard: validation against the literature

Steady 2D rolls, Pr = 1, no-slip isothermal plates, periodic, k = π (one wavelength in a
box of length 2). Published values: Wen, Goluskin & Doering, *Steady Rayleigh–Bénard
convection between no-slip boundaries*, J. Fluid Mech. 933, R4 (2022), supplementary
Table 1S (arXiv:2008.08752).

| Ra | Nu, Dedalus (this repo) | Nu, Wen et al. (2022) |
|---|---|---|
| 4500 | 2.025985118 | 2.025985 |
| 5000 | 2.111713590 | 2.111714 |

- Resolution: 32 × 32 and 48 × 48 modes give the same Nu to 1e-10.
- Newton converges quadratically (|δq|/|q| ≈ 1e-13 in 7–9 steps). The translation null
  mode is removed by imposing the roll's mirror symmetry after each step.
- Consistency: the 2-roll state in a box of length 4 equals the 1-roll state in a box of
  length 2 to all printed digits.

Production states (box length 4, used by `configs/rb2d.yaml`). Two distinct one-wavelength
steady states coexist: state A (Newton from the linear mode) and state B (Newton from the
pseudo-time-marched roll). B exists over the whole range and is the "1 roll" target; at
Ra = 5500 Newton from the linear mode also lands on B, so A may end in a fold between
Ra 5000 and 5500. At Ra = 5000 there are therefore at least four steady states.

| Ra | Nu, 1 roll (B, target) | Nu, 1 roll (A) | Nu, 2 rolls (k = π) | Nu, 3 rolls (k = 3π/2) |
|---|---|---|---|---|
| 4500 | 1.52713 | 1.38546 | 2.02599 | 1.85389 |
| 5000 | 1.63167 | 1.45166 | 2.11171 | 1.96142 |
| 5500 | 1.72069 | — | 2.18739 | 2.05527 |

Regenerate with `references/make_rb2d.sh` (needs the Dedalus environment; see the script
headers in `scripts/references/`).

## Cross-checks

- The in-repo finite-volume 3D solver (`braid/physics/references/rb3d_solver.py`) is an independent
  check on Dedalus: it agrees to 2.4e-3 (rolls) and 4.0e-3 (square cell). It is used only as a
  fallback when no Dedalus file exists for a parameter value; `scripts/references/validate_rb3d.py`
  writes the comparison to `references/rb3d/validation.json`.
- RB 3D square cell (Dedalus, 16² × 24, Ra = 5000): Newton converges to |δq|/|q| = 2e-14 in 8 steps,
  Nu = 1.98537.

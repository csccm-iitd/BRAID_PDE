"""Spectral evaluation of Dedalus reference fields at arbitrary points.

Dedalus stores fields on a Fourier (periodic, uniform) × Chebyshev (Gauss) grid. A field
is evaluated anywhere by its Fourier series in the periodic directions and barycentric
(Lagrange) interpolation on the Chebyshev nodes in z, which is exact for the discrete
solution: references are read at full spectral accuracy, with no interpolation error.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BarycentricInterpolator


def _fourier_rows(xq: np.ndarray, n: int, L: float) -> np.ndarray:
    """Real-FFT synthesis matrix [M, n//2 + 1] (with the factor 2 on paired modes)."""
    k = 2 * np.pi / L * np.arange(n // 2 + 1)
    E = np.exp(1j * np.outer(xq, k)) / n
    E[:, 1:(n + 1) // 2] *= 2.0
    return E


def _cheb_rows(z: np.ndarray, zq: np.ndarray) -> np.ndarray:
    return BarycentricInterpolator(z, np.eye(len(z)), axis=0)(zq)


def evaluate(field: np.ndarray, grid: dict, pts: np.ndarray) -> np.ndarray:
    """field on the grid ([Nx, Nz] or [Nx, Ny, Nz]); pts [M, d] with z last -> [M]."""
    L = float(grid['L'])
    Lz = _cheb_rows(np.asarray(grid['z']).ravel(), pts[:, -1])
    if field.ndim == 2:
        C = np.fft.rfft(field, axis=0)                                    # [kx, z]
        Ex = _fourier_rows(np.mod(pts[:, 0], L), field.shape[0], L)
        return np.real(np.einsum('mk,kj,mj->m', Ex, C, Lz))
    C = np.fft.fft(np.fft.rfft(field, axis=1), axis=0)                    # [kx, ky, z]
    nx, ny = field.shape[:2]
    kx = 2 * np.pi / L * np.fft.fftfreq(nx, 1.0 / nx)
    Ex = np.exp(1j * np.outer(np.mod(pts[:, 0], L), kx)) / nx
    Ey = _fourier_rows(np.mod(pts[:, 1], L), ny, L)
    return np.real(np.einsum('ma,mb,abj,mj->m', Ex, Ey, C, Lz))

"""Scoring up to symmetry: the image of a reference field nearest to a prediction.

Steady patterns in a periodic box are defined only up to translations along the periodic
axes (and reflections), so a prediction is compared with the closest translated / mirrored
copy of the reference. The best translation maximises the cross-correlation, found by FFT on
a zero-padded (finer) grid with a parabolic refinement of the peak, and is applied exactly as
a Fourier phase shift.
"""
from __future__ import annotations

import itertools

import numpy as np


def _mirror(Y: np.ndarray, axis: int, signs: np.ndarray) -> np.ndarray:
    """x -> -x on a periodic grid (index i -> -i mod n), with per-channel sign flips."""
    return np.roll(np.flip(Y, axis), 1, axis=axis) * signs


def align_periodic(mu, y, shape: tuple, periodic: tuple, mirrors: dict | None = None,
                   pad: int = 16):
    """mu, y: flattened fields on a grid of `shape` (last axis: channels). periodic: grid axes
    along which the pattern may be translated. mirrors: {axis: per-channel signs} of allowed
    reflections (all combinations are tried). Returns the aligned image of y, shaped like y."""
    M, Y = (np.asarray(a, dtype=float).reshape(shape) for a in (mu, y))
    mirrors = mirrors or {}
    best = None
    for combo in itertools.product((False, True), repeat=len(mirrors)):
        Yi = Y
        for (axis, signs), on in zip(mirrors.items(), combo, strict=True):
            if on:
                Yi = _mirror(Yi, axis, np.asarray(signs, dtype=float))
        Fy = np.fft.fftn(Yi, axes=periodic)
        other = tuple(a for a in range(len(shape)) if a not in periodic)
        cross = (np.conj(Fy) * np.fft.fftn(M, axes=periodic)).sum(other)     # over the rest
        fine = [pad * shape[a] for a in periodic]
        big = np.zeros(fine, dtype=complex)                                  # zero-padded spectrum
        idx = [np.fft.fftfreq(shape[a], 1.0 / shape[a]).astype(int) for a in periodic]
        big[np.ix_(*[i % f for i, f in zip(idx, fine, strict=True)])] = cross
        c = np.fft.ifftn(big).real
        j = np.unravel_index(int(np.argmax(c)), c.shape)
        if best is None or c[j] > best[0]:
            shift = []
            for d, jd in enumerate(j):                                       # parabolic peak per axis
                lo, hi = list(j), list(j)
                lo[d], hi[d] = (jd - 1) % c.shape[d], (jd + 1) % c.shape[d]
                a, b, e = c[tuple(lo)], c[j], c[tuple(hi)]
                frac = 0.5 * (a - e) / (a - 2 * b + e) if a - 2 * b + e < 0 else 0.0
                s = (jd + frac) / pad
                shift.append(s - shape[periodic[d]] if s > shape[periodic[d]] / 2 else s)
            best = (c[j], shift, Fy)
    _, shift, Fy = best
    phase = np.ones(1)
    for d, a in enumerate(periodic):
        k = np.fft.fftfreq(shape[a], 1.0 / shape[a])
        view = [1] * len(shape)
        view[a] = shape[a]
        phase = phase * np.exp(-2j * np.pi * k * shift[d] / shape[a]).reshape(view)
    out = np.fft.ifftn(Fy * phase, axes=periodic).real
    return out.reshape(np.shape(y)).astype(np.asarray(y).dtype)

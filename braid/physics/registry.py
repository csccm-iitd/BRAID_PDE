"""Build a Problem from its config block: {name: ..., <constructor arguments>}."""
from __future__ import annotations

from .allen_cahn import AllenCahn1D
from .bratu import Bratu1D, Bratu2D
from .rayleigh_benard import RayleighBenard2D
from .rayleigh_benard_3d import RayleighBenard3D

PROBLEMS = {'bratu1d': Bratu1D, 'bratu2d': Bratu2D, 'allen_cahn1d': AllenCahn1D,
            'rb2d': RayleighBenard2D, 'rb3d': RayleighBenard3D}


def make(cfg: dict):
    cfg = dict(cfg)
    return PROBLEMS[cfg.pop('name')](**cfg)

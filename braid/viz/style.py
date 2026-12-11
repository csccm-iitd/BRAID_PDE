"""Shared figure style for the paper, the project page and the animations.

One palette and one set of rcParams, so every figure reads as one system.
Colours follow the branch, never its rank: branch 0 always takes the first
branch colour, branch 1 the second, and so on. Reference solutions are ink,
uncertainty is the branch colour at low opacity, densities and energies use the
palette's sequential map.

    from braid.viz import style
    style.use('paper', palette='ember')     # 'paper' (AAAI, serif) or 'web'
    fig = style.figure(width='column')
    style.save(fig, 'figures/landscape')   # writes .pdf, .png and .svg
"""
from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# half-width of a central 90% Gaussian interval, in standard deviations: the nominal level
# of every band and coverage number in the paper
Z90 = 1.6448536269514722


@dataclass(frozen=True)
class Palette:
    name: str
    branch: tuple          # branch colours, in branch order
    density: tuple         # light -> dark ramp for probability densities
    energy: tuple          # dark (low energy) -> light ramp for energy landscapes
    accent: str            # highlights (e.g. the fold, a selected parameter)


PALETTES = {
    'ember': Palette('ember', ('#1d4e89', '#f26419', '#2a9d8f'),
                     ('#ffffff', '#dbe7f3', '#9fbfdf', '#5b8fc7', '#2f69a8', '#1d4e89', '#10305a'),
                     ('#0b1d33', '#1d4e89', '#5b8fc7', '#cfe0f0', '#ffffff'), '#f6ae2d'),
    'dusk': Palette('dusk', ('#355c7d', '#f67280', '#6c5b7b'),
                    ('#ffffff', '#f6dfe3', '#eeb3bd', '#d97b8e', '#a8556e', '#6c3a5c', '#3b1f3f'),
                    ('#1e1530', '#4a3866', '#8a6d9e', '#e3d3e6', '#ffffff'), '#f8b195'),
    'aurora': Palette('aurora', ('#3a0ca3', '#f72585', '#4cc9f0'),
                      ('#ffffff', '#e4dcf7', '#b9a6ee', '#8a67de', '#6236c4', '#3a0ca3', '#1f055c'),
                      ('#10002b', '#3c096c', '#7b2cbf', '#e0aaff', '#ffffff'), '#fca311'),
    'terra': Palette('terra', ('#264653', '#e76f51', '#e9c46a'),
                     ('#ffffff', '#dfe9e6', '#a8c7c0', '#6aa39a', '#2a9d8f', '#1f6f68', '#164a4a'),
                     ('#132a30', '#264653', '#2a9d8f', '#d5ece7', '#ffffff'), '#f4a261'),
}

INK = '#1a1a1a'
INK_2 = '#55534e'      # secondary text, axes
MUTED = '#a3a19b'      # tertiary marks, reference contours
SURFACE = '#fcfcfb'

# AAAI: 3.3in column, 7in text width
WIDTH = {'column': 3.3, 'text': 7.0, 'web': 12.0}

# the active palette (set by use())
P: Palette = PALETTES['ember']
BRANCH = P.branch


def cmap(kind: str = 'density') -> LinearSegmentedColormap:
    """The active palette's sequential map: 'density' (light -> dark) or 'energy'."""
    return LinearSegmentedColormap.from_list(f'{P.name}_{kind}', getattr(P, kind))


# Field figures use one map per role, in every figure: the solution and its prediction
# share 'field', the absolute error is warm, the posterior std is a distinct cool green.
ROLE_MAPS = {
    'field': None,                                                     # palette density map
    'error': ['#ffffff', '#f9c9a8', '#f26419', '#8a2f05'],
    'std': ['#ffffff', '#cfe8dc', '#5fa88a', '#1f5c47'],
}


def role_cmap(role: str) -> LinearSegmentedColormap:
    """Colormap for a field-figure role: 'field', 'error' or 'std'."""
    if role == 'field':
        return cmap('density')
    return LinearSegmentedColormap.from_list(f'role_{role}', ROLE_MAPS[role])


def colorbar(fig, im, ax, ticks: int = 3):
    """Compact colorbar, the same size in every figure (about 60% of the panel height)."""
    from matplotlib.ticker import MaxNLocator
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.03, aspect=12, fraction=0.06)
    cb.ax.tick_params(labelsize=small() - 1, length=1.5, width=0.4)
    cb.outline.set_linewidth(0.4)
    cb.locator = MaxNLocator(ticks)
    cb.formatter.set_powerlimits((-2, 2))
    cb.update_ticks()
    return cb


# Typography measured from clean NeurIPS figures (Lin et al., 2024) with PyMuPDF: all
# figure text in LaTeX Computer Modern (9 pt titles and labels, 8 pt ticks and legends;
# one step above the reference, for legibility),
# short centred titles without panel letters, small-caps row labels, one shared legend
# below the figure, few ticks, a light grid, thin outward ticks. Exact column widths and
# constrained layout follow the `tueplots` conventions.
PREAMBLE = {
    'paper': r'\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}',
    'web': (r'\usepackage{helvet}\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}'
            r'\renewcommand{\familydefault}{\sfdefault}\usepackage{sansmath}\sansmath'),
}
SIZES = {'paper': (9.0, 8.0), 'web': (14.0, 12.0)}       # (titles and labels, ticks and legend) in pt
BASE_WIDTH = {'paper': 0.6, 'web': 0.9}                    # axes line width in pt
GRID = '#e3e3e3'
MODE = 'paper'


def _rc(mode: str) -> dict:
    base, small = SIZES[mode]
    bw = BASE_WIDTH[mode]
    return {
        'text.usetex': True,
        'text.latex.preamble': PREAMBLE[mode],
        'font.family': 'serif' if mode == 'paper' else 'sans-serif',
        'font.size': base,
        'axes.titlesize': base,
        'axes.labelsize': base,
        'xtick.labelsize': small,
        'ytick.labelsize': small,
        'legend.fontsize': small,
        'axes.titlelocation': 'center',
        'axes.titlepad': 4.0,
        'axes.labelpad': 2.0,
        'text.color': INK,
        'axes.edgecolor': INK_2,
        'axes.labelcolor': INK,
        'axes.linewidth': bw,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.axisbelow': True,
        'axes.grid': False,
        'grid.color': GRID,
        'grid.linewidth': 0.5,
        'xtick.color': INK_2,
        'ytick.color': INK_2,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.width': bw,
        'ytick.major.width': bw,
        'xtick.minor.width': bw / 2,
        'ytick.minor.width': bw / 2,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.minor.size': 0.0,
        'ytick.minor.size': 0.0,
        'xtick.major.pad': 2.0,
        'ytick.major.pad': 2.0,
        'lines.linewidth': 2 * bw,
        'lines.markersize': 3.0,
        'lines.solid_capstyle': 'round',
        'patch.linewidth': bw,
        'legend.frameon': False,
        'legend.handlelength': 1.8,
        'legend.columnspacing': 1.6,
        'legend.borderaxespad': 0.2,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'figure.constrained_layout.use': True,
        'figure.constrained_layout.h_pad': 0.03,
        'figure.constrained_layout.w_pad': 0.03,
        'figure.constrained_layout.wspace': 0.04,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.015,
        'savefig.dpi': 300 if mode == 'paper' else 200,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'path',
        'axes.prop_cycle': mpl.cycler(color=list(P.branch) + [INK_2]),
    }


def use(mode: str = 'paper', palette: str | None = None) -> None:
    """Apply the style: 'paper' (Computer Modern via LaTeX, 9/8 pt) or 'web' (sans, 14/12 pt)."""
    global P, BRANCH, MODE
    if palette is not None:
        P = PALETTES[palette]
        BRANCH = P.branch
    if mode not in SIZES:
        raise ValueError(mode)
    MODE = mode
    rc = _rc(mode)
    if shutil.which('latex') is None:         # no TeX install: mathtext with a similar look
        rc.update({'text.usetex': False, 'mathtext.fontset': 'cm' if mode == 'paper' else 'dejavusans',
                   'font.serif': ['cmr10', 'DejaVu Serif'], 'axes.formatter.use_mathtext': True})
    mpl.rcParams.update(rc)


def small() -> float:
    """Font size for in-plot annotations (tick and legend size)."""
    return SIZES[MODE][1]


GOLDEN = (5 ** 0.5 - 1) / 2


def figure(width: str | float = 'column', height: float | None = None, aspect: float = GOLDEN,
           **kw):
    """A figure at the venue's exact width: 'column' (3.3 in) or 'text' (7.0 in).

    Give the height in inches for the paper, or an aspect ratio (height / width). In
    'web' mode the same figure is enlarged proportionally (same aspect ratio, so the
    layout is identical), and the web font sizes scale with it."""
    w = WIDTH.get(width, width) if isinstance(width, str) else width
    h = height if height is not None else w * aspect
    if MODE == 'web':
        scale = WIDTH['web'] / WIDTH['text']
        w, h = w * scale, h * scale
    return plt.figure(figsize=(w, h), **kw)


def smallcaps(text: str) -> str:
    return rf'\textsc{{{text}}}'


def few_ticks(ax, x: int = 4, y: int = 4) -> None:
    """At most x / y major ticks, at round values."""
    from matplotlib.ticker import MaxNLocator
    if x:
        ax.xaxis.set_major_locator(MaxNLocator(x))
    if y:
        ax.yaxis.set_major_locator(MaxNLocator(y))


def grid(ax, axis: str = 'both') -> None:
    ax.grid(True, axis=axis, color=GRID, lw=0.5)


def bare(ax, square: bool = True) -> None:
    """No ticks, a thin light frame, square box: for images, densities and landscapes."""
    if square:
        ax.set_box_aspect(1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(MUTED)
        s.set_linewidth(0.5)


def legend_below(fig, handles, labels, ncol: int | None = None) -> None:
    """One shared legend centred under the whole figure."""
    fig.legend(handles, labels, loc='outside lower center', ncol=ncol or len(labels),
               frameon=False)


def _sentence(t: str) -> str:
    """Capitalise the first letter of a text label; math (starting with $ or a macro) is left alone."""
    return t[0].upper() + t[1:] if t and t[0].isalpha() and t[0].islower() else t


def sentence_case(fig) -> None:
    """Sentence case for every title, axis label, legend entry and annotation of a figure."""
    texts = list(fig.texts)
    for leg in fig.legends:
        texts += leg.get_texts()
    for ax in fig.axes:
        texts += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        if ax.get_legend():
            texts += ax.get_legend().get_texts()
    for t in texts:
        t.set_text(_sentence(t.get_text()))


def save(fig, path: str, formats: Iterable[str] = ('pdf', 'png', 'svg')) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    sentence_case(fig)
    for ext in formats:
        fig.savefig(f'{path}.{ext}')

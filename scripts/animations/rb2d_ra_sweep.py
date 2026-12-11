"""Animation: one model, three convection states, sweeping the Rayleigh number.

Left: the temperature perturbation T' of each predicted state as Ra moves through the training
range, with tracer particles carried by the predicted velocity. Right: the Nusselt number
(heat transport) of each state against Ra, from the predicted wall gradient; dots are Dedalus
references, hollow at the Ra never solved during training. Writes docs/assets/rb2d_ra_sweep.gif.

    python scripts/animations/rb2d_ra_sweep.py [--run RUN] [--frames 96]
"""
import argparse
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.train.trainer import component_mean  # noqa: E402
from braid.viz import style  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402

TEMP = LinearSegmentedColormap.from_list('temp', ['#10305a', '#1d4e89', '#9fbfdf', '#ffffff',
                                                  '#f9c9a8', '#f26419', '#8a2f05'])
SEEN, HELD_OUT = (4500.0, 5000.0, 5500.0), (4750.0, 5250.0)
NAMES = ('1 roll', '2 rolls', '3 rolls')
FILES = ('n1b', 'n2', 'n3')


def fields(problem, model, Ra, nx=120, nz=31):
    """Per roll count: (u_x, u_z, T') on the grid [nx + 1, nz], periodic endpoint included."""
    xs = np.arange(nx) * problem.L / nx
    zs = np.linspace(0.0, 1.0, nz)
    gx, gz = np.meshgrid(xs, zs, indexing='ij')
    x = torch.as_tensor(np.stack([gx.ravel(), gz.ravel()], -1), dtype=torch.get_default_dtype())
    eta = problem.to_eta(Ra)[0]
    out = {}
    with torch.no_grad():
        for k in range(model.K):
            u = component_mean(model, eta, k, x, n=8).numpy().reshape(nx, nz, -1)
            n = int(np.argmax(np.abs(np.fft.rfft(u[:, nz // 2, 1]))[1:]) + 1)
            f = np.stack([u[..., 0], u[..., 1], u[..., 3]], -1)
            out[n] = np.concatenate([f, f[:1]], 0)
    return out, np.append(xs, problem.L), zs


def nusselt(problem, model, Ra, h=1e-3):
    """1 − d⟨T'⟩/dz at the lower wall (T' vanishes there), for each roll count."""
    xs = np.arange(64) * problem.L / 64
    pts = [np.stack([xs, np.full(64, z)], -1) for z in (0.0, h, 2 * h)]
    x = torch.as_tensor(np.concatenate(pts), dtype=torch.get_default_dtype())
    eta = problem.to_eta(Ra)[0]
    out = {}
    with torch.no_grad():
        for k in range(model.K):
            u = component_mean(model, eta, k, x, n=8).numpy()
            T0, T1, T2 = u[:, 3].reshape(3, 64).mean(1)
            n = int(np.argmax(np.abs(np.fft.rfft(component_mean(
                model, eta, k, torch.as_tensor(np.stack([xs, np.full(64, 0.5)], -1),
                                               dtype=torch.get_default_dtype()), n=8)[:, 1].numpy()))[1:]) + 1)
            out[n] = 1.0 - (-3 * T0 + 4 * T1 - T2) / (2 * h)
    return out


def reference_nu(Ra):
    d = f'references/rb2d/Ra{Ra:g}'
    return [float(np.load(f'{d}/rb2d_Ra{Ra:g}_L4_{f}.npz')['Nu']) for f in FILES]


def advect(p, vel, dt, L):
    def wrap(q):
        return np.stack([q[:, 0] % L, np.clip(q[:, 1], 0.015, 0.985)], -1)
    k1 = vel(wrap(p))
    return wrap(p + dt * vel(wrap(p + 0.5 * dt * k1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='runs/final/rb2d/rb2d_s0')
    ap.add_argument('--frames', type=int, default=96)
    ap.add_argument('--tracers', type=int, default=110)
    ap.add_argument('--check', action='store_true', help='print Nu against the references, then stop')
    ap.add_argument('--out', default='docs/assets/rb2d_ra_sweep.gif')
    a = ap.parse_args()
    style.use('web', palette='ember')
    problem, model, _ = load_run(a.run)
    Ras = np.linspace(4500, 5500, 21)
    nu = {float(r): nusselt(problem, model, float(r)) for r in Ras}
    refs = {r: reference_nu(r) for r in SEEN + HELD_OUT}
    if a.check:
        for r in sorted(refs):
            print(int(r), [f'{nu[r][n + 1]:.4f}/{refs[r][n]:.4f}' for n in range(3)])
        return
    half = a.frames // 2
    sweep = 5000 - 500 * np.cos(np.pi * np.arange(half) / (half - 1))
    frames_Ra = np.concatenate([sweep, sweep[::-1]])
    cache = {}
    for r in sorted(set(np.round(sweep, 3))):
        cache[r], xs, zs = fields(problem, model, float(r))
    vmax = max(np.abs(c[n][..., 2]).max() for c in cache.values() for n in c)
    speed = max(np.abs(c[n][..., :2]).max() for c in cache.values() for n in c)
    dt = 0.05 / speed * 4                     # a tracer crosses a roll in a few seconds at most
    rng = np.random.default_rng(0)
    box = np.array([problem.L, 1.0])
    tracers = [rng.uniform([0.0, 0.03], box - [0.0, 0.03], (a.tracers, 2)) for _ in NAMES]
    trails = [[] for _ in NAMES]
    images = []
    for r in frames_Ra:
        state = cache[round(float(r), 3)]
        fig = plt.figure(figsize=(9.6, 4.4))
        gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1], hspace=0.12, wspace=0.16,
                              left=0.07, right=0.98, top=0.9, bottom=0.13)
        for i, n in enumerate((1, 2, 3)):
            f = state[n]
            vel = RegularGridInterpolator((xs, zs), f[..., :2])
            tracers[i] = advect(tracers[i], vel, dt, problem.L)
            trails[i] = (trails[i] + [tracers[i]])[-5:]
            ax = fig.add_subplot(gs[i, 0])
            ax.imshow(f[..., 2].T, origin='lower', extent=(0, problem.L, 0, 1), cmap=TEMP, vmin=-vmax,
                      vmax=vmax, aspect='auto', interpolation='bilinear')
            for age, p in enumerate(trails[i]):
                ax.scatter(p[:, 0], p[:, 1], s=1.2 + 1.1 * age, color='white', lw=0,
                           alpha=0.18 + 0.17 * age)
            style.bare(ax, square=False)
            ax.set_xlim(0, problem.L)
            ax.set_ylim(0, 1)
            ax.set_ylabel(NAMES[i])
        fig.axes[0].set_title(rf'One model, $Ra = {r:.0f}$')
        ax = fig.add_subplot(gs[:, 1])
        for i, n in enumerate((1, 2, 3)):
            ax.plot(Ras, [nu[float(q)][n] for q in Ras], color=style.BRANCH[i], label=NAMES[i])
            ax.plot(SEEN, [refs[q][i] for q in SEEN], 'o', color=style.BRANCH[i], ms=6, mec='white', mew=0.8)
            ax.plot(HELD_OUT, [refs[q][i] for q in HELD_OUT], 'o', mfc='white', mec=style.BRANCH[i], ms=6, mew=1.4)
            ax.plot(r, np.interp(r, Ras, [nu[float(q)][n] for q in Ras]), 'o', color=style.BRANCH[i], ms=10,
                    mec='black', mew=1.0, zorder=5)
        ax.axvline(r, color=style.MUTED, lw=0.8, zorder=0)
        ax.set_xlabel('Rayleigh number')
        ax.set_ylabel('Nusselt number')
        ax.set_title('Heat transport')
        ax.legend(frameon=False, loc='center right')
        style.grid(ax)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=105)
        plt.close(fig)
        images.append(Image.open(buf).convert('RGB'))
    pal = images[len(images) // 4].convert('P', palette=Image.ADAPTIVE, colors=256)
    frames = [im.quantize(palette=pal, dither=Image.NONE) for im in images]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    print('saved', a.out, f'{os.path.getsize(a.out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()

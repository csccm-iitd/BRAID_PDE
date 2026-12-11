"""Animation: tracer particles carried by BRAID's predicted convection flow, one box per branch.

The predicted posterior-mean velocity of each mixture component is sampled once on a grid,
then particles are advected through it (RK2, periodic in x and y). Particles are coloured
by the local temperature perturbation T' (warm rising, cool sinking); the camera orbits
slowly. Writes docs/assets/rb3d_flow.gif.

    python scripts/animations/rb3d_flow.py [--run RUN] [--Ra 5000] [--frames 150]
"""
import argparse
import os
import sys

import numpy as np
import pyvista as pv
import torch
from PIL import Image
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.train.trainer import component_mean  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures'))
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BACKGROUND, BOX = '#0b1d33', '#5b8fc7'     # ember navy, light ember blue
# T' map for a dark background: the cool end is lifted to a bright blue so it stays visible
TEMP_DARK = LinearSegmentedColormap.from_list('temp_dark', ['#4cc3ff', '#8fd3f4', '#e8eef5',
                                                            '#f9c9a8', '#f26419', '#ff7b29'])

pv.OFF_SCREEN = True


def flow_fields(problem, model, Ra, n=40):
    """Per component: interpolators for velocity [3] and T' on [0, L]^2 x [0, 1]."""
    L, nz = problem.L, n // 2 + 1
    xs, zs = np.linspace(0, L, n + 1), np.linspace(0, 1, nz)   # endpoint included: periodic
    gx, gy, gz = np.meshgrid(xs, xs, zs, indexing='ij')
    x = torch.as_tensor(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], -1), dtype=torch.get_default_dtype())
    eta = problem.to_eta(Ra)[0]
    out = []
    for k in range(model.K):
        u = component_mean(model, eta, k, x).numpy().reshape(n + 1, n + 1, nz, -1)
        out.append((RegularGridInterpolator((xs, xs, zs), u[..., :3]),
                    RegularGridInterpolator((xs, xs, zs), u[..., 4])))
    return out


def advect(p, vel, dt, L):
    def wrap(q):
        q = q.copy()
        q[:, :2] %= L
        q[:, 2] = np.clip(q[:, 2], 0.01, 0.99)
        return q
    k1 = vel(wrap(p))
    return wrap(p + dt * vel(wrap(p + 0.5 * dt * k1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='runs/final/rb3d/rb3d_s0')
    ap.add_argument('--Ra', type=float, default=5000.0)
    ap.add_argument('--frames', type=int, default=90)
    ap.add_argument('--particles', type=int, default=900)
    ap.add_argument('--dt', type=float, default=0.004)
    ap.add_argument('--trail', type=int, default=6)
    ap.add_argument('--components', default=None, help='comma-separated component indices')
    ap.add_argument('--out', default='docs/assets/rb3d_flow.gif')
    ap.add_argument('--names', default='Rolls along y,Rolls along x,Square cells')
    a = ap.parse_args()
    problem, model, _ = load_run(a.run)
    L = problem.L
    fields = flow_fields(problem, model, a.Ra)
    ks = [int(k) for k in a.components.split(',')] if a.components else list(range(len(fields)))
    rng = np.random.default_rng(0)
    pts = [np.column_stack([rng.uniform(0, L, (a.particles, 2)), rng.uniform(0.03, 0.97, a.particles)])
           for _ in ks]
    tmax = max(float(np.abs(fields[k][1].values).max()) for k in ks)
    names = a.names.split(',')
    frames = []
    hist = [[q.copy()] for q in pts]                 # recent positions, for fading trails
    plots = [pv.Plotter(off_screen=True, window_size=(400, 340)) for _ in ks]
    for f in range(a.frames + a.trail):
        for j, k in enumerate(ks):
            p = plots[j]
            p.clear()
            p.set_background(BACKGROUND)
            vel, temp = fields[k]
            pts[j] = advect(pts[j], vel, a.dt, L)
            hist[j] = (hist[j] + [pts[j].copy()])[-a.trail:]
            for age, q in enumerate(reversed(hist[j])):
                jump = np.abs(q - pts[j])[:, :2].max(1) > L / 2      # hide trails across the wrap
                cloud = pv.PolyData(q[~jump])
                cloud['T'] = temp(pts[j][~jump])
                w = 1 - age / a.trail
                p.add_mesh(cloud, scalars='T', cmap=TEMP_DARK, clim=(-0.6 * tmax, 0.6 * tmax),
                           point_size=1.5 + 3.5 * w, opacity=0.15 + 0.85 * w ** 2,
                           render_points_as_spheres=True, show_scalar_bar=False, ambient=0.5)
            box = pv.Box((0, L, 0, L, 0, 1))
            p.add_mesh(box.extract_feature_edges(), color=BOX, line_width=2)
            p.add_text(names[k], position='upper_edge', font_size=11, color='white')
        if f < a.trail:                              # let the trails grow before recording
            continue
        ang = 2 * np.pi * (f - a.trail) / a.frames   # one full orbit: the loop closes on the view
        c = np.array([L / 2, L / 2, 0.45])
        d = np.array([np.sin(ang), -np.cos(ang), 0.55])
        dist = 0.82 * L / np.tan(np.radians(15))      # fit one box (30° view angle)
        shots = []
        for p in plots:
            p.camera_position = [tuple(c + dist * d / np.linalg.norm(d)), tuple(c), (0, 0, 1)]
            p.enable_anti_aliasing('ssaa')
            shots.append(p.screenshot(return_img=True))
        frames.append(Image.fromarray(np.concatenate(shots, 1)))
    for p in plots:
        p.close()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    pal = frames[0].convert('P', palette=Image.ADAPTIVE, colors=200)
    frames = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=True)
    print('wrote', a.out, f'({len(frames)} frames)')


if __name__ == '__main__':
    main()

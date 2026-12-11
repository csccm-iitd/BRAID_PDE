"""Figure: Rayleigh–Bénard 3D, the convection patterns from one model at one Ra.

Rows: the model's components, each matched to its nearest reference. Columns: the
reference, the predicted posterior mean, its absolute error and the posterior standard
deviation, all of the temperature perturbation T'. Reference and mean are drawn as two
isosurfaces (warm rising and cool sinking fluid) over a translucent mid-plane slice; error
and std as a cutaway (mid-plane and the two visible side walls). Rendered off-screen with
PyVista, composed with the shared style.

    python scripts/figures/rb3d_patterns.py [--web] [--run RUN] [--Ra 5000] [--out PATH]
"""
import argparse
import os
import sys

import numpy as np
import pyvista as pv
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from braid.viz import style  # noqa: E402
from braid.viz.runs import load_run  # noqa: E402

pv.OFF_SCREEN = True
TITLES = ('Reference', 'Predicted mean', 'Absolute error', 'Predictive s.d.')
NAMES = {'roll_y': 'Rolls along $y$', 'roll_x': 'Rolls along $x$', 'square': 'Square cells'}
# diverging map for T', as in the RB 2D figure
TEMP = LinearSegmentedColormap.from_list('temp', ['#10305a', '#1d4e89', '#9fbfdf', '#ffffff',
                                                  '#f9c9a8', '#f26419', '#8a2f05'])
WARM, COOL, EDGE, MUTED_EDGE = '#f26419', '#1d4e89', '#55534e', '#a3a19b'
T_CH = 4                                     # model channels: u_x, u_y, u_z, p, T


def _plotter(size):
    p = pv.Plotter(off_screen=True, window_size=(size, int(size * 0.8)))
    p.set_background('white')
    return p


def _finish(p, L, path, outline=True):
    if outline:
        p.add_mesh(pv.Box((0, L, 0, L, 0, 1)).extract_feature_edges(), color=EDGE, line_width=2)
    p.camera_position = [(2.9 * L, -1.5 * L, 2.6), (L / 2, L / 2, 0.42), (0, 0, 1)]
    p.camera.zoom(1.05)
    p.enable_anti_aliasing('ssaa')
    img = p.screenshot(path, return_img=True)
    p.close()
    m = (img[..., :3] < 250).any(-1)        # crop the white margin
    r, c = np.where(m)
    return img[max(r.min() - 8, 0):r.max() + 8, max(c.min() - 8, 0):c.max() + 8]


def _grid(F, L):
    F = np.concatenate([F, F[:1]], 0)                 # periodic grid in x, y: close it at L
    F = np.concatenate([F, F[:, :1]], 1)
    nx, ny, nz = F.shape
    g = pv.ImageData(dimensions=(nx, ny, nz), spacing=(L / (nx - 1), L / (ny - 1), 1 / (nz - 1)))
    g.point_data['f'] = F.ravel(order='F')
    return g


def isosurfaces(T, L, level, path, size=900):
    """T' as isosurfaces at ±level over a translucent mid-plane slice."""
    g = _grid(T, L)
    p = _plotter(size)
    p.add_mesh(g.slice(normal='z', origin=(L / 2, L / 2, 0.5)), scalars='f', cmap=TEMP,
               clim=(-1.6 * level, 1.6 * level), opacity=0.55, show_scalar_bar=False)
    for lv, c in ((level, WARM), (-level, COOL)):
        s = g.contour([lv], scalars='f')
        if s.n_points:
            p.add_mesh(s.smooth(n_iter=40), color=c, smooth_shading=True, specular=0.35,
                       specular_power=20, ambient=0.15)
    return _finish(p, L, path)


def cutaway(F, L, cmap, vmax, path, size=900):
    """A non-negative field on the mid-plane and the two side walls facing the camera."""
    g = _grid(F, L)
    p = _plotter(size)
    eps = 1e-6
    for normal, origin in (('z', (L / 2, L / 2, 0.5)), ('x', (L - eps, L / 2, 0.5)),
                           ('y', (L / 2, eps, 0.5))):
        p.add_mesh(g.slice(normal=normal, origin=origin), scalars='f', cmap=cmap, clim=(0, vmax),
                   show_scalar_bar=False, lighting=False)
    return _finish(p, L, path)


def block(F, L, cmap, clim, path, size=900):
    """The lower half of the box (z <= 1/2) as a solid block coloured by F: its top face is
    the mid-plane, where the pattern is strongest; the full box is drawn as a faint outline."""
    g = _grid(F, L)
    half = g.clip(normal='z', origin=(L / 2, L / 2, 0.5), invert=True).extract_surface()
    p = _plotter(size)
    p.add_mesh(half, scalars='f', cmap=cmap, clim=clim, show_scalar_bar=False, lighting=True,
               ambient=0.85, diffuse=0.22, specular=0.0)
    p.add_mesh(pv.Box((0, L, 0, L, 0, 0.5)).extract_feature_edges(), color=EDGE, line_width=2)
    p.add_mesh(pv.Box((0, L, 0, L, 0, 1)).extract_feature_edges(), color=MUTED_EDGE,
               line_width=1.2, opacity=0.6)
    return _finish(p, L, path, outline=False)


@torch.no_grad()
def components(problem, model, Ra, x, n, chunk=300):
    """Per component: (k, rho, mean [N, ch], std [N, ch]) from posterior samples."""
    eta = problem.to_eta(Ra)
    rho = model.branch.probs(eta)[0].numpy()
    parts = []
    for xc in x.split(chunk):           # the basis is large: evaluate a few hundred points at a
        torch.manual_seed(0)            # time, with the same posterior draws for every chunk
        parts.append(model.predict(eta[0], xc, n=n))
    pred = {'u': torch.cat([q['u'] for q in parts], 1), 'branch': parts[0]['branch']}
    out = []
    for k in range(model.K):
        u = pred['u'][pred['branch'] == k]
        if len(u) > 1:
            out.append((k, float(rho[k]), u.mean(0), u.std(0)))
    return out


def cube_figure(rows, L, shape, tmp, out):
    """Rows: reference, predicted mean, absolute error, posterior std; columns: branches.
    Each row shares one colour scale across the branches (the first two share T')."""
    tmax = max(float(np.abs(r['y']).max()) for r in rows)
    emax = max(float(r['err'].max()) for r in rows)
    smax = max(float(r['sd'].max()) for r in rows)
    spec = (('y', TEMP, (-tmax, tmax)), ('mu', TEMP, (-tmax, tmax)),
            ('err', style.role_cmap('error'), (0, emax)), ('sd', style.role_cmap('std'), (0, smax)))
    fig = style.figure('text', height=5.2)
    axes = fig.subplots(4, len(rows), squeeze=False, gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for i, (key, cm, lim) in enumerate(spec):
        for j, r in enumerate(rows):
            ax = axes[i, j]
            ax.imshow(block(r[key].reshape(shape), L, cm, lim, f'{tmp}/{key}{j}.png'))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"{NAMES.get(r['ref'], r['ref'])}\n" + rf"$\rho = {r['rho']:.2f}$")
        axes[i, 0].set_ylabel(TITLES[i])
        if i != 1:                          # reference and mean share the first colorbar
            cb = style.colorbar(fig, ScalarMappable(Normalize(*lim), cm),
                                list(axes[i:i + 2, -1]) if i == 0 else axes[i, -1])
            if i == 0:
                cb.set_label(r"$T'$", fontsize=style.small())
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    style.save(fig, out)
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--web', action='store_true')
    ap.add_argument('--run', default='runs/final/rb3d/rb3d_s0')
    ap.add_argument('--Ra', type=float, default=5000.0)
    ap.add_argument('--n', type=int, default=40, help='grid points per horizontal direction')
    ap.add_argument('--samples', type=int, default=192)
    ap.add_argument('--out', default='figures/rb3d_patterns')
    ap.add_argument('--layout', choices=('isosurface', 'cube'), default='isosurface',
                    help="'isosurface': rows are branches; 'cube': rows are the four panels, "
                         'columns the branches, each a half-height block')
    a = ap.parse_args()
    style.use('web' if a.web else 'paper', palette='ember')
    if a.web and a.out == ap.get_default('out'):      # like the other figure scripts: web output goes to *_web
        a.out += '_web'
    problem, model, rec = load_run(a.run)
    T_cal = rec.get('calibration', {}).get('T', 1.0)      # held-out temperature, as in 2D
    L, n, nz = problem.L, a.n, a.n // 2 + 1
    xs, zs = torch.arange(n) * (L / n), torch.linspace(0, 1, nz)      # periodic in x, y (align)
    gx, gy, gz = torch.meshgrid(xs, xs, zs, indexing='ij')
    x = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], -1)
    ch = list(problem.eval_channels)
    refs = {k: f(x)[:, ch] for k, f in problem.references(a.Ra).items()}
    rows = []
    for k, rho, mu, sd in components(problem, model, a.Ra, x, a.samples):
        m = mu[:, ch]
        aligned = {}                          # each reference's image nearest to this mean
        for r, y in refs.items():
            aligned[r] = torch.as_tensor(problem.align(m.flatten().numpy(), y.flatten().numpy(),
                                                       n=n)).reshape(y.shape)
        best = min(aligned, key=lambda r: float((m - aligned[r]).norm() / aligned[r].norm()))
        y = aligned[best][:, ch.index(T_CH)].numpy()
        t = mu[:, T_CH].numpy()
        rows.append(dict(k=k, rho=rho, ref=best, y=y, mu=t, err=np.abs(t - y),
                         sd=T_cal * sd[:, T_CH].numpy()))
        print(f'component {k}: nearest {best}, rho {rho:.2f}', flush=True)
    rows.sort(key=lambda r: list(NAMES).index(r['ref']) if r['ref'] in NAMES else 99)
    level = 0.35 * max(float(np.abs(r['y']).max()) for r in rows)
    tmp = os.path.join(os.path.dirname(a.out) or '.', '_rb3d_tiles')
    os.makedirs(tmp, exist_ok=True)
    shape = (n, n, nz)
    if a.layout == 'cube':
        cube_figure(rows, L, shape, tmp, a.out)
        return
    fig = style.figure('text', height=1.45 * len(rows))
    axes = fig.subplots(len(rows), 4, squeeze=False, gridspec_kw=dict(wspace=0.12, hspace=0.05))
    for i, r in enumerate(rows):
        evmax, svmax = float(r['err'].max()), float(r['sd'].max())
        tiles = (isosurfaces(r['y'].reshape(shape), L, level, f'{tmp}/ref{i}.png'),
                 isosurfaces(r['mu'].reshape(shape), L, level, f'{tmp}/mean{i}.png'),
                 cutaway(r['err'].reshape(shape), L, style.role_cmap('error'), evmax, f'{tmp}/err{i}.png'),
                 cutaway(r['sd'].reshape(shape), L, style.role_cmap('std'), svmax, f'{tmp}/std{i}.png'))
        for j, img in enumerate(tiles):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j >= 2:
                sm = ScalarMappable(Normalize(0, evmax if j == 2 else svmax),
                                    style.role_cmap('error' if j == 2 else 'std'))
                style.colorbar(fig, sm, ax)
            if i == 0:
                ax.set_title(TITLES[j])
        axes[i, 0].set_ylabel(f"{NAMES.get(r['ref'], r['ref'])}\n" + rf"$\rho = {r['rho']:.2f}$")
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    style.save(fig, a.out)
    print('wrote', a.out, '| held-out T =', round(T_cal, 2))


if __name__ == '__main__':
    main()

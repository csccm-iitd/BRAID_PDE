"""An exactly solvable two-dimensional picture of BRAID's Gibbs target.

The 1D Bratu problem  u'' + λ e^u = 0,  u(0) = u(1) = 0  has the closed-form
solutions

    u_θ(x) = -2 log cosh(θ (x - 1/2) / 2) + 2 log cosh(θ / 4),
    θ = sqrt(2λ) cosh(θ / 4),

which has two roots θ_lower < θ_upper for λ < λ_c ≈ 3.5138 (the fold), one at
λ_c and none above. We use them to build a two-dimensional "decoder"

    z = (z1, z2) ∈ R²  ↦  u_z(x) = u_{θ(z1)}(x) + s2 z2 sin(πx),
    θ(z1) = θ_c exp(s1 z1),

whose image contains both exact branches (at z2 = 0), and place BRAID's Gibbs
target on it:

    p_β(z) ∝ N(z; 0, I) exp(-β E(z)),   E(z) = mean_x R[u_z](x)²,

with R the PDE residual (the boundary conditions hold by construction). The
prior N(0, I) plays the role of the whitened inducing-variable prior. Because
z is two-dimensional, everything the theory talks about can be computed
exactly on a grid: the normaliser, the branch weights, the basins, the
separation δ(λ), and the Laplace limit of Theorem 4.3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import brentq, minimize_scalar

LAMBDA_C = None   # filled lazily by fold()


def _logcosh(y):
    a = y.abs() if torch.is_tensor(y) else np.abs(y)
    if torch.is_tensor(y):
        return a + torch.log1p(torch.exp(-2 * a)) - math.log(2.0)
    return a + np.log1p(np.exp(-2 * a)) - math.log(2.0)


def fold() -> tuple[float, float]:
    """(λ_c, θ_c): the fold of the Bratu branch diagram, λ(θ) = θ² / (2 cosh²(θ/4))."""
    res = minimize_scalar(lambda t: -t ** 2 / (2 * math.cosh(t / 4) ** 2),
                          bounds=(1.0, 10.0), method='bounded', options={'xatol': 1e-12})
    return -res.fun, res.x


def branch_thetas(lam: float) -> list[float]:
    """Roots of θ = sqrt(2λ) cosh(θ/4): [θ_lower, θ_upper] (empty above the fold)."""
    lam_c, th_c = fold()
    if lam > lam_c:
        return []
    f = lambda t: t - math.sqrt(2 * lam) * math.cosh(t / 4)
    if abs(lam - lam_c) < 1e-12:
        return [th_c, th_c]
    return [brentq(f, 1e-9, th_c), brentq(f, th_c, 60.0)]


@dataclass
class BratuManifold:
    lam: float = 2.0
    s1: float = 0.5        # scale of the amplitude coordinate (log θ)
    s2: float = 0.3        # scale of the shape perturbation
    n_x: int = 128         # interior collocation points

    def __post_init__(self):
        self.lam_c, self.theta_c = fold()
        self.x = (torch.arange(self.n_x, dtype=torch.float64) + 0.5) / self.n_x
        self.phi = torch.sin(math.pi * self.x)
        self.phi_xx = -math.pi ** 2 * self.phi

    # -- decoder ---------------------------------------------------------
    def theta(self, z1):
        return self.theta_c * torch.exp(self.s1 * z1)

    def field(self, z: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
        """u_z(x) for z of shape [n, 2]; returns [n, len(x)]."""
        x = self.x if x is None else x
        th = self.theta(z[:, :1])
        a = th / 2
        u0 = -2 * _logcosh(a * (x - 0.5)) + 2 * _logcosh(th / 4)
        return u0 + self.s2 * z[:, 1:2] * torch.sin(math.pi * x)

    def residual(self, z: torch.Tensor) -> torch.Tensor:
        """R[u_z](x) = u'' + λ e^u at the interior points, analytic derivatives."""
        th = self.theta(z[:, :1])
        a = th / 2
        y = a * (self.x - 0.5)
        sech2 = torch.exp(-2 * _logcosh(y))
        p = self.s2 * z[:, 1:2]
        u_xx = -2 * a ** 2 * sech2 + p * self.phi_xx
        exp_u = torch.exp(2 * _logcosh(th / 4)) * sech2 * torch.exp(p * self.phi)
        return u_xx + self.lam * exp_u

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        return (self.residual(z) ** 2).mean(-1)

    def log_target(self, z: torch.Tensor, beta: float) -> torch.Tensor:
        """Unnormalised log p_β(z) = log N(z; 0, I) - β E(z) (up to a constant)."""
        return -0.5 * (z ** 2).sum(-1) - beta * self.energy(z)

    # -- exact structure ---------------------------------------------------
    def minima(self) -> torch.Tensor:
        """The exact branches in z-coordinates, [K, 2] (zero energy)."""
        th = branch_thetas(self.lam)
        return torch.tensor([[math.log(t / self.theta_c) / self.s1, 0.0] for t in th],
                            dtype=torch.float64)

    def hessian(self, z0: torch.Tensor) -> torch.Tensor:
        return torch.autograd.functional.hessian(lambda z: self.energy(z[None])[0], z0)

    def laplace_weights(self) -> np.ndarray:
        """Theorem 4.3 limit: ρ*_k ∝ Π(z_k) det(H_k)^{-1/2}."""
        zs = self.minima()
        w = np.array([math.exp(-0.5 * float(z @ z)) / math.sqrt(float(torch.det(self.hessian(z))))
                      for z in zs])
        return w / w.sum()


@dataclass
class Grid:
    """The target tabulated on a regular grid: exact normaliser, basins, weights."""
    manifold: BratuManifold
    lo: tuple = (-3.5, -3.5)
    hi: tuple = (3.5, 3.5)
    n: int = 401

    def __post_init__(self):
        m = self.manifold
        self.z1 = torch.linspace(self.lo[0], self.hi[0], self.n, dtype=torch.float64)
        self.z2 = torch.linspace(self.lo[1], self.hi[1], self.n, dtype=torch.float64)
        Z1, Z2 = torch.meshgrid(self.z1, self.z2, indexing='ij')
        self.Z = torch.stack([Z1.reshape(-1), Z2.reshape(-1)], -1)
        self.dA = float((self.z1[1] - self.z1[0]) * (self.z2[1] - self.z2[0]))
        with torch.no_grad():
            self.E = torch.cat([m.energy(c) for c in self.Z.split(20000)]).reshape(self.n, self.n)
        self.basin = self._basins()

    def _basins(self) -> torch.Tensor:
        """Label each grid cell by the energy minimum that discrete steepest descent reaches.

        Every cell points to its lowest 8-neighbour (or itself); pointer
        jumping follows the chains to their sinks, and each sink is labelled by
        the nearest exact minimum. This is the watershed of E on the grid.
        """
        mins = self.manifold.minima()
        n = self.n
        if len(mins) == 0:
            return torch.zeros(n, n, dtype=torch.long)
        E = self.E.numpy()
        pad = np.pad(E, 1, constant_values=np.inf)
        idx = np.arange(n * n).reshape(n, n)
        ipad = np.pad(idx, 1, constant_values=-1)
        best, nxt = E.copy(), idx.copy()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == dj == 0:
                    continue
                cand = pad[1 + di:n + 1 + di, 1 + dj:n + 1 + dj]
                better = cand < best
                best = np.where(better, cand, best)
                nxt = np.where(better, ipad[1 + di:n + 1 + di, 1 + dj:n + 1 + dj], nxt)
        nxt = nxt.reshape(-1)
        for _ in range(int(np.ceil(np.log2(n * n))) + 2):
            nxt = nxt[nxt]
        sinks = self.Z[torch.from_numpy(nxt)]
        return torch.cdist(sinks, mins).argmin(1).reshape(n, n)

    # -- exact integrals at any temperature -------------------------------
    def _local_boxes(self, beta: float, n: int = 241, c: float = 9.0, cap: float = 1.2):
        """Fine grids aligned with each minimum's Hessian, wide enough for the
        Laplace scale 1/sqrt(β λ_i) but capped; they resolve the sharp peaks
        that the coarse grid cannot at large β."""
        m, boxes = self.manifold, []
        u = torch.linspace(-1, 1, n, dtype=torch.float64)
        U1, U2 = torch.meshgrid(u, u, indexing='ij')
        for zk in m.minima():
            ev, V = torch.linalg.eigh(m.hessian(zk))
            half = torch.clamp(c / torch.sqrt(beta * ev.clamp(min=1e-12)), max=cap)
            coords = torch.stack([U1.reshape(-1) * half[0], U2.reshape(-1) * half[1]], -1)
            Z = zk + coords @ V.T
            dA = float(4 * half[0] * half[1] / (n - 1) ** 2)
            boxes.append((zk, V, half, Z, dA))
        return boxes

    def _parts(self, beta: float):
        """List of (points, cell area, log p̃, basin label) whose union tiles the grid."""
        m = self.manifold
        lp_coarse = (-0.5 * (self.Z ** 2).sum(-1) - beta * self.E.reshape(-1))
        keep = torch.ones_like(lp_coarse, dtype=torch.bool)
        parts, earlier = [], []
        for zk, V, half, Z, dA in self._local_boxes(beta):
            keep &= ~(((self.Z - zk) @ V).abs() <= half).all(-1)
            own = torch.ones(len(Z), dtype=torch.bool)       # overlapping boxes: first one wins
            for zj, Vj, hj in earlier:
                own &= ~(((Z - zj) @ Vj).abs() <= hj).all(-1)
            earlier.append((zk, V, half))
            Z = Z[own]
            with torch.no_grad():
                lp = -0.5 * (Z ** 2).sum(-1) - beta * torch.cat([m.energy(c) for c in Z.split(20000)])
            parts.append((Z, dA, lp, self.basin_of(Z)))
        parts.append((self.Z[keep], self.dA, lp_coarse[keep], self.basin.reshape(-1)[keep]))
        return parts

    def exact(self, beta: float) -> dict:
        """log Z and branch weights of p_β, accurate from β ~ 1 to β ~ 1e5."""
        parts = self._parts(beta)
        mx = max(float(lp.max()) for _, _, lp, _ in parts)
        K = max(int(self.basin.max()) + 1, 1)
        mass = torch.zeros(K, dtype=torch.float64)
        for _, dA, lp, lab in parts:
            w = torch.exp(lp - mx) * dA
            mass += torch.bincount(lab, weights=w, minlength=K)
        total = float(mass.sum())
        return dict(log_Z=mx + math.log(total) - math.log(2 * math.pi),
                    rho=(mass / total).numpy())

    def sample_exact(self, beta: float, n: int, generator=None) -> torch.Tensor:
        """Exact samples from p_β using the same tiling (jittered within each cell)."""
        parts = self._parts(beta)
        mx = max(float(lp.max()) for _, _, lp, _ in parts)
        Zs, ws, hs = [], [], []
        for Z, dA, lp, _ in parts:
            Zs.append(Z)
            ws.append(torch.exp(lp - mx) * dA)
            hs.append(torch.full((len(Z),), math.sqrt(dA), dtype=torch.float64))
        Z, w, h = torch.cat(Zs), torch.cat(ws), torch.cat(hs)
        idx = torch.multinomial(w / w.sum(), n, replacement=True, generator=generator)
        jit = (torch.rand(n, 2, generator=generator, dtype=torch.float64) - 0.5) * h[idx, None] * 0.5
        return Z[idx] + jit

    def density(self, beta: float) -> torch.Tensor:
        """Normalised p_β on the grid (sums to 1 / dA)."""
        lp = -0.5 * (self.Z ** 2).sum(-1).reshape(self.n, self.n) - beta * self.E
        lp = lp - lp.max()
        p = torch.exp(lp)
        return p / (p.sum() * self.dA)

    def log_Z(self, beta: float) -> float:
        """log ∫ N(z;0,I) exp(-β E(z)) dz (the normaliser of p_β)."""
        lp = -0.5 * (self.Z ** 2).sum(-1).reshape(self.n, self.n) - beta * self.E
        mx = lp.max()
        return float(mx + torch.log(torch.exp(lp - mx).sum() * self.dA) - math.log(2 * math.pi))

    def branch_weights(self, beta: float) -> np.ndarray:
        p = self.density(beta) * self.dA
        K = int(self.basin.max()) + 1
        return np.array([float(p[self.basin == k].sum()) for k in range(K)])

    def barrier(self) -> float:
        """Mountain-pass height between the two branches, sqrt(E) at the saddle.

        Exact on the grid: cells are added in order of increasing energy and merged
        with their 8-neighbours (union-find); the barrier is the energy at which the
        cells of the two minima first become connected, i.e. the minimum over
        grid paths joining the branches of the maximum energy along the path.
        """
        mins = self.manifold.minima()
        if len(mins) < 2:
            return 0.0
        inside = all(self.lo[d] <= float(z[d]) <= self.hi[d] for z in mins[:2] for d in (0, 1))
        if not inside:
            raise ValueError('a branch minimum lies outside the grid; enlarge lo / hi')
        n, E = self.n, self.E.numpy().reshape(-1)
        h1, h2 = float(self.z1[1] - self.z1[0]), float(self.z2[1] - self.z2[0])
        cells = [int(round((float(z[0]) - self.lo[0]) / h1)) * n
                 + int(round((float(z[1]) - self.lo[1]) / h2)) for z in mins[:2]]
        parent = np.arange(n * n)
        active = np.zeros(n * n, dtype=bool)

        def find(i):
            root = i
            while parent[root] != root:
                root = parent[root]
            while parent[i] != root:
                parent[i], i = root, parent[i]
            return root
        for c in np.argsort(E):
            active[c] = True
            i, j = divmod(int(c), n)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if (di or dj) and 0 <= a < n and 0 <= b < n and active[a * n + b]:
                        parent[find(a * n + b)] = find(int(c))
            if active[cells[0]] and active[cells[1]] and find(cells[0]) == find(cells[1]):
                return float(np.sqrt(E[c]))
        return float('nan')

    def separation(self, radius: float = 0.35) -> float:
        """δ: min of sqrt(E) outside balls of the given radius around the minima."""
        mins = self.manifold.minima()
        d = torch.cdist(self.Z, mins).min(1).values.reshape(self.n, self.n)
        return float(torch.sqrt(self.E[d > radius].min()))

    def sample(self, beta: float, n: int, generator=None) -> torch.Tensor:
        """Exact samples from p_β (grid inverse CDF plus uniform jitter in the cell)."""
        p = (self.density(beta) * self.dA).reshape(-1)
        idx = torch.multinomial(p, n, replacement=True, generator=generator)
        h1, h2 = float(self.z1[1] - self.z1[0]), float(self.z2[1] - self.z2[0])
        jit = (torch.rand(n, 2, generator=generator, dtype=torch.float64) - 0.5) * torch.tensor([h1, h2])
        return self.Z[idx] + jit

    def basin_of(self, z: torch.Tensor) -> torch.Tensor:
        """Basin label of arbitrary points (nearest grid cell)."""
        def cell(d):
            frac = (z[:, d] - self.lo[d]) / (self.hi[d] - self.lo[d])
            return (frac * (self.n - 1)).round().long().clamp(0, self.n - 1)
        i, j = cell(0), cell(1)
        return self.basin[i, j]

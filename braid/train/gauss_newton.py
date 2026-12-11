"""Matrix-free Levenberg–Marquardt for least-squares problems  min_w ½‖r(w)‖².

    from braid.train.gauss_newton import gauss_newton
    history = gauss_newton(lambda w: residual_vector(w), w, steps=20)

Each step solves (JᵀJ + λI) d = −Jᵀr by conjugate gradients, using only Jacobian-vector
products from autograd: Jᵀv is one backward pass; Jv is the double-backward trick (the
derivative of the linear map u ↦ Jᵀu with respect to u). So the residual may itself use
autograd (e.g. PDE residuals that differentiate the field in space). A step is accepted
only if it lowers the loss; otherwise λ grows (up to `max_damping`) and the step is
retried. Unlike first-order methods, a Newton-type step heads for the nearest root, which
keeps it from sliding along the flat valleys that connect nearby solution branches.

`mask` (same shape as w, 0/1) restricts the update to a subset of the weights, e.g. the
pressure weights alone. Every call starts from `damping`, so a masked solve followed by a
full solve does not inherit the damping a converged first phase drove up.
"""
from __future__ import annotations

from collections.abc import Callable

import torch


def _cg(apply, b, iters: int, rtol: float):
    """Conjugate gradients for apply(x) = b (apply symmetric positive definite)."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = float((r * r).sum())
    stop = rtol * rr
    for _ in range(iters):
        if rr <= stop or rr == 0.0:
            break
        Ap = apply(p)
        alpha = rr / float((p * Ap).sum())
        x += alpha * p
        r -= alpha * Ap
        rn = float((r * r).sum())
        p = r + (rn / rr) * p
        rr = rn
    return x


def gauss_newton(residual: Callable[[torch.Tensor], torch.Tensor], w: torch.Tensor, steps: int,
                 cg_iters: int = 200, damping: float = 1e-2, max_damping: float = 1e3,
                 mask: torch.Tensor | None = None, cg_rtol: float = 1e-10,
                 callback: Callable[[int, dict], None] | None = None) -> list[dict]:
    """Run up to `steps` Levenberg–Marquardt steps on ½‖residual(w)‖², updating w in place.

    residual(w) must return a 1-D tensor that is differentiable in w. Stops early when no
    damping up to `max_damping` lowers the loss (a minimum, to working precision).
    Returns one dict per step: loss before/after, damping used, accepted.
    """
    M = torch.ones_like(w) if mask is None else mask.to(w.dtype)
    lam = damping
    history = []
    for it in range(steps):
        w0 = w.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            r = residual(w0).reshape(-1)
            u = torch.zeros_like(r, requires_grad=True)
            JTu, = torch.autograd.grad(r, w0, u, create_graph=True)       # linear in u

            def JTv(v, r=r, w0=w0):
                return M * torch.autograd.grad(r, w0, v, retain_graph=True)[0]

            def Jv(v, JTu=JTu, u=u):
                return torch.autograd.grad(JTu, u, M * v, retain_graph=True)[0]
            g = JTv(r.detach())
        loss0 = 0.5 * float((r.detach() ** 2).sum())
        if float((g * g).sum()) == 0.0:
            history.append(dict(loss=loss0, new_loss=loss0, damping=lam, accepted=False))
            break
        accepted, loss1 = False, loss0
        while True:
            with torch.enable_grad():
                d = _cg(lambda p, lam=lam: JTv(Jv(p)) + lam * p, -g, cg_iters, cg_rtol)
            with torch.enable_grad():
                loss1 = 0.5 * float((residual((w0 + d).detach()).detach() ** 2).sum())
            if loss1 < loss0:
                accepted = True
                break
            if lam >= max_damping:
                break
            lam = min(lam * 4, max_damping)
        rec = dict(loss=loss0, new_loss=loss1 if accepted else loss0, damping=lam, accepted=accepted)
        history.append(rec)
        if not accepted:
            break
        with torch.no_grad():
            w.copy_(w0.detach() + d)
        lam = max(lam / 3, 1e-12)
        if callback is not None:
            callback(it, rec)
    return history


def _jacobian(residual, w0: torch.Tensor, cols: torch.Tensor, batch: int):
    """r [m] and J [m, len(cols)] (columns of the free weights) of one residual block, by
    batched Jacobian-vector products (double backward); the block's graph is freed after."""
    w0 = w0.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        r = residual(w0).reshape(-1)
        u = torch.zeros_like(r, requires_grad=True)
        JTu, = torch.autograd.grad(r, w0, u, create_graph=True)
        E = torch.zeros(len(cols), w0.numel(), dtype=w0.dtype, device=w0.device)
        E[torch.arange(len(cols)), cols] = 1.0
        J = torch.cat([torch.autograd.grad(JTu, u, E[i:i + batch], retain_graph=True,
                                           is_grads_batched=True)[0]
                       for i in range(0, len(cols), batch)]).T
    return r.detach(), J.detach()


def basis_jets(decoder, jets, x: torch.Tensor, n_weights: int, batch: int = 64,
               point_chunk: int = 500) -> torch.Tensor:
    """Jets of every basis field of a decoder linear in its weights: [N, Q, n_weights], with
    column j = jets(decoder(x, e_j), x) for the unit vector e_j. Computed once (spatial
    autograd, in chunks of points and columns); the jets of any w are then Phi @ w."""
    out = []
    for xc in torch.split(x, point_chunk):
        cols = []
        for i in range(0, n_weights, batch):
            n = min(batch, n_weights - i)
            E = torch.zeros(n, n_weights, dtype=x.dtype, device=x.device)
            E[torch.arange(n), i + torch.arange(n)] = 1.0
            with torch.enable_grad():
                xx = xc[None].expand(n, -1, -1).clone().requires_grad_(True)
                cols.append(jets(decoder(xx, E), xx).detach().permute(1, 2, 0))   # [Nc, Q, n]
        out.append(torch.cat(cols, -1))
    return torch.cat(out)


class JetResidual:
    """A residual r(t) = g(Phi @ (w_fixed + t)) of a linear decoder's weights, from the basis
    jets Phi [N, Q, n] (`basis_jets`) and a pointwise-plus-global map g: jets [1, N, Q] ->
    residual (no spatial autograd, so it composes with torch.func). Its exact Jacobian is
    J[:, j] = g'(jets) · Phi[..., j], one forward-mode product per column, which costs
    O(N Q) instead of a double backward through the decoder: `gauss_newton_blocks` uses it.
    """

    def __init__(self, g, Phi: torch.Tensor, w_fixed: torch.Tensor | None = None, batch: int = 256):
        self.g, self.Phi, self.batch = g, Phi, batch
        self.w_fixed = torch.zeros(Phi.shape[-1], dtype=Phi.dtype, device=Phi.device) \
            if w_fixed is None else w_fixed.detach()

    def jets_of(self, t):
        return (self.Phi @ (self.w_fixed + t.reshape(-1)))[None]

    def __call__(self, t):
        return self.g(self.jets_of(t)).reshape(-1)

    def jacobian(self, t, cols):
        j0 = self.jets_of(t.detach())
        r = self.g(j0).reshape(-1)

        def column(dj):
            return torch.func.jvp(lambda j: self.g(j).reshape(-1), (j0,), (dj[None],))[1]
        J = torch.cat([torch.func.vmap(column)(self.Phi[..., c].permute(2, 0, 1))
                       for c in torch.split(cols, self.batch)]).T
        return r.detach(), J.detach()


def gauss_newton_blocks(residuals: list[Callable[[torch.Tensor], torch.Tensor]], w: torch.Tensor,
                        steps: int, damping: float = 1e-2, max_damping: float = 1e3,
                        mask: torch.Tensor | None = None, batch: int = 64,
                        callback: Callable[[int, dict], None] | None = None) -> list[dict]:
    """Levenberg–Marquardt on ½ Σ_b ‖r_b(w)‖², the residual given as blocks (e.g. chunks of
    collocation points), with the same acceptance and damping rules as `gauss_newton`.

    A block with a `jacobian(w, cols) -> (r, J)` method (e.g. `JetResidual`) supplies its own
    Jacobian; for others it is built by batched double backward. The Jacobian is assembled
    explicitly one block at a time, so peak memory is one block's
    graph plus J itself, and each damped step is a direct (Cholesky) solve of
    (JᵀJ + λI) d = −Jᵀr. For many residual rows and up to ~10⁴ weights this is both leaner and
    faster than conjugate gradients on a graph of all the points.
    """
    flat = w.reshape(-1)
    cols = torch.arange(flat.numel(), device=w.device) if mask is None else \
        torch.nonzero(mask.reshape(-1) > 0).flatten()

    def loss_at(v):
        with torch.enable_grad():
            return 0.5 * sum(float((rb(v).detach() ** 2).sum()) for rb in residuals)

    lam = damping
    history = []
    for it in range(steps):
        w0 = w.detach().clone()
        H = torch.zeros(len(cols), len(cols), dtype=w.dtype, device=w.device)
        g = torch.zeros(len(cols), dtype=w.dtype, device=w.device)
        loss0 = 0.0
        for rb in residuals:
            r, J = rb.jacobian(w0, cols) if hasattr(rb, 'jacobian') else _jacobian(rb, w0, cols, batch)
            H += J.T @ J
            g += J.T @ r
            loss0 += 0.5 * float((r ** 2).sum())
        if float((g * g).sum()) == 0.0:
            history.append(dict(loss=loss0, new_loss=loss0, damping=lam, accepted=False))
            break
        eye = torch.eye(len(cols), dtype=w.dtype, device=w.device)
        accepted, loss1 = False, loss0
        while True:
            L, info = torch.linalg.cholesky_ex(H + lam * eye)
            if int(info) == 0:
                d = torch.cholesky_solve(-g[:, None], L)[:, 0]
                trial = w0.reshape(-1).clone()
                trial[cols] += d
                loss1 = loss_at(trial.view_as(w))
                if loss1 < loss0:
                    accepted = True
                    break
            if lam >= max_damping:
                break
            lam = min(lam * 4, max_damping)
        rec = dict(loss=loss0, new_loss=loss1 if accepted else loss0, damping=lam, accepted=accepted)
        history.append(rec)
        if not accepted:
            break
        with torch.no_grad():
            w.copy_(trial.view_as(w))
        lam = max(lam / 3, 1e-12)
        if callback is not None:
            callback(it, rec)
    return history

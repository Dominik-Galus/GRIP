"""Model-agnostic part of GRIP: the norm-balanced combination of the two gradients.

At every update of the base unlearning method, with ``g_u`` the gradient of the method's own loss and
``g_r`` the gradient of the replay loss (match the frozen initial model on retain inputs):

    N_u    = ||g_u||                          at the first update
    N_u    = beta * N_u + (1 - beta) * ||g_u||  afterwards (beta = 0.9)
    lambda = N_u / ||g_r||                     (0 when ||g_r|| = 0)
    g      = g_u + lambda * g_r

Norms are global L2 norms over all trained parameters. The base method's optimizer, clipping and
schedule then run unchanged on ``g``.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence

import torch

EMA_BETA = 0.9
EPS = 1e-12


def global_norm(tensors: Iterable[Optional[torch.Tensor]]) -> float:
    """L2 norm of the concatenation of ``tensors`` (``None`` entries count as zero), computed in fp32."""
    parts = [torch.linalg.vector_norm(t.detach().float()).to("cpu") for t in tensors if t is not None]
    if not parts:
        return 0.0
    return float(torch.stack(parts).norm())


class NormBalancer:
    """``lambda = EMA_beta(||g_u||) / ||g_r||``. Stateful: keeps the moving average of ``||g_u||``."""

    def __init__(self, beta: float = EMA_BETA, eps: float = EPS) -> None:
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        self.beta, self.eps = float(beta), float(eps)
        self.ema: Optional[float] = None

    def weight(self, norm_u: float, norm_r: float) -> Dict[str, float]:
        """Update the moving average with ``norm_u`` and return ``lambda`` with the norms it used."""
        self.ema = norm_u if self.ema is None else self.beta * self.ema + (1.0 - self.beta) * norm_u
        lam = self.ema / norm_r if norm_r > self.eps else 0.0
        return {"lambda": float(lam), "norm_u": float(norm_u), "norm_r": float(norm_r), "norm_ref": float(self.ema)}

    def combine(self, g_u: Sequence[Optional[torch.Tensor]],
                g_r: Sequence[Optional[torch.Tensor]]) -> "tuple[List[Optional[torch.Tensor]], Dict[str, float]]":
        """``g_u + lambda * g_r`` per tensor (``None`` = zero gradient), with the statistics of this update."""
        info = self.weight(global_norm(g_u), global_norm(g_r))
        lam = info["lambda"]
        out: List[Optional[torch.Tensor]] = []
        for u, r in zip(g_u, g_r):
            if u is None and r is None:
                out.append(None)
            elif r is None or lam == 0.0:
                out.append(u)
            elif u is None:
                out.append(lam * r)
            else:
                out.append(u + lam * r.to(device=u.device, dtype=u.dtype))
        return out, info

    def apply(self, params: Sequence[torch.nn.Parameter],
              replay_backward: Callable[[], Optional[Dict[str, float]]]) -> Dict[str, float]:
        """In-place GRIP step on ``params``.

        On entry ``p.grad`` holds the base method's gradient ``g_u`` (call this right before
        ``optimizer.step()``). ``replay_backward`` back-propagates the replay loss into freshly zeroed
        gradients and may return scalars to log. On exit ``p.grad = g_u + lambda * g_r``.
        """
        params = list(params)
        g_u = [None if p.grad is None else p.grad.detach().clone() for p in params]
        for p in params:
            p.grad = None
        extra = replay_backward() or {}
        g_r = [None if p.grad is None else p.grad.detach() for p in params]
        combined, info = self.combine(g_u, g_r)
        for p, g in zip(params, combined):
            p.grad = None if g is None else g.to(dtype=p.dtype)
        info.update(extra)
        return info

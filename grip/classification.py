"""GRIP for image-classifier unlearning (SalUn, SCRUB).

At every optimizer step of the base method, with the base gradient ``g_u`` already in ``p.grad``:

    g_r     = grad_theta (1/B) sum_b || f_theta(x_b) - f_theta0(x_b) ||_2^2      (logits, B retain images)
    N_u     = ||g_u||_2 at the first step, then beta * N_u + (1 - beta) * ||g_u||_2    (beta = 0.9)
    lambda  = N_u / ||g_r||_2  if ||g_r||_2 > 1e-12, else 0
    p.grad <- g_u + lambda * g_r                                            (then the base optimizer, unchanged)

Choices that keep a (base, base + GRIP) seed pair identical apart from the replay term:

* ``f_theta0`` is a frozen copy of the model the base method starts from (SCRUB: its own teacher).
* The replay forward runs the student in eval mode, like the teacher and like the evaluator: BatchNorm uses its
  running statistics, and the replay batch never updates the running statistics the base method sees. Dropout is
  off in both. In BatchNorm networks the base method's own train-mode forward has already moved the running
  statistics when GRIP runs, so the replay loss is small but not 0 at the first step; GRIP anchors that drift too.
* Replay batches come from a separate ``torch.Generator`` seeded from the run seed, so the base method's random
  draws (data order, SalUn random labels, ...) are the same as in the base run.
* The replay batch of B images is pushed through in micro-batches whose gradients accumulate. The student is in
  eval mode, so this is the full-batch gradient (up to float summation order) at the memory of a micro-batch.
* Norms are global L2 norms over the parameters the base method trains (``requires_grad``). For SalUn the saliency
  mask is applied to both gradients before the norms (``grad_mask``), so ``g = M * (g_u + lambda g_r)``.
* The replay pool is held out from evaluation: retain training images that no retain evaluator scores, never
  forget images, never test images (``heldout_pool_indices``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from torch import nn

from .core import EMA_BETA, EPS, NormBalancer

DEFAULT_BATCH = 128
DEFAULT_MICRO_BATCH = 32
SEED_OFFSET = 7_919_000        # replay generator seed = run seed + SEED_OFFSET


def add_grip_args(parser) -> None:
    """Command-line flags of GRIP for an ``argparse`` parser."""
    g = parser.add_argument_group("GRIP")
    g.add_argument("--grip", action="store_true",
                   help="add the GRIP replay gradient to every optimizer step of the base method")
    g.add_argument("--grip-batch", type=int, default=DEFAULT_BATCH, help="replay batch size B")
    g.add_argument("--grip-micro-batch", type=int, default=DEFAULT_MICRO_BATCH,
                   help="replay forward/backward in chunks of this many images (same gradient, less memory)")
    g.add_argument("--grip-beta", type=float, default=EMA_BETA, help="EMA momentum of ||g_u||")
    g.add_argument("--grip-workers", type=int, default=2, help="DataLoader workers of the replay pool")
    g.add_argument("--grip-pool", type=str, default="heldout", choices=["heldout", "retain_train"],
                   help="heldout: retain training images that no retain evaluator scores (default); "
                        "retain_train: all retain training images (use it when retain accuracy is measured "
                        "on the whole retained training split)")


def heldout_pool_indices(split, mode: str = "heldout") -> List[int]:
    """Training-set indices of the replay pool.

    ``split`` is a ``stability_gap.cls.Split`` (any object with ``train_retain``, ``train_forget`` and
    ``retain_eval`` attributes: training-set indices, and ``{split name: indices}``). Indices scored by a retain
    evaluator on the ``train`` split are removed; test-split evaluators share no image with the training set.
    ``mode="retain_train"`` returns all retain training indices.
    """
    retain = [int(i) for i in split.train_retain]
    if mode == "retain_train":
        return retain
    if mode != "heldout":
        raise ValueError(f"unknown pool mode {mode!r}")
    scored = set()
    for name, indices in split.retain_eval.items():
        if name == "train":
            scored.update(int(i) for i in indices)
    forget = set(int(i) for i in split.train_forget)
    pool = [i for i in retain if i not in scored and i not in forget]
    if not pool:
        raise ValueError("GRIP: no held-out retain training image is left (retain accuracy is measured on the "
                         "whole retained training split). Use mode='retain_train' to replay on the base "
                         "method's own retain data, or measure retain accuracy on a subset (eval_subset).")
    return pool


def _norm(grads: Iterable[torch.Tensor]) -> float:
    """Global L2 norm, computed on the gradients' device in fp32."""
    grads = list(grads)
    if not grads:
        return 0.0
    return float(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads]).norm().item())


class GRIP:
    """Replay on retain images towards a frozen initial model, combined with the base gradient.

    ``student``: the model being unlearned. ``teacher``: frozen copy of it at theta_0 (set to eval mode and
    ``requires_grad=False`` here). ``train_set``: dataset returning ``(image, label, ...)``; ``pool_indices``:
    indices into it. Call ``apply()`` after the base method's backward and before ``optimizer.step()``,
    or wrap the optimizer with ``GripOptimizer``.
    """

    def __init__(self, student: nn.Module, teacher: nn.Module, train_set, pool_indices: Sequence[int],
                 batch_size: int = DEFAULT_BATCH, device=None, seed: int = 0, beta: float = EMA_BETA,
                 grad_mask: Optional[Dict[str, torch.Tensor]] = None, num_workers: int = 2,
                 micro_batch: int = DEFAULT_MICRO_BATCH) -> None:
        self.student, self.teacher = student, teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.train_set = train_set
        self.pool = list(pool_indices)
        if not self.pool:
            raise ValueError("GRIP: empty replay pool")
        self.batch_size = int(batch_size)
        self.micro_batch = max(1, min(int(micro_batch or batch_size), self.batch_size))
        if device is None:
            device = next(student.parameters()).device
        self.device = device
        self.beta = float(beta)
        self.balancer = NormBalancer(beta=self.beta, eps=EPS)
        self.grad_mask = grad_mask
        self.gen = torch.Generator()          # CPU generator, independent of the global RNG
        self.gen.manual_seed(int(seed) + SEED_OFFSET)
        self.num_workers = int(num_workers)
        self._it = None
        self.steps = 0
        self.history: List[Dict[str, float]] = []

    @property
    def ema(self) -> Optional[float]:
        """Current moving average of ``||g_u||`` (``None`` before the first step)."""
        return self.balancer.ema

    def _named_params(self):
        return [(n, p) for n, p in self.student.named_parameters() if p.requires_grad]

    def _mask(self, name: str, g: torch.Tensor) -> torch.Tensor:
        if self.grad_mask is not None and name in self.grad_mask:
            return g * self.grad_mask[name].to(device=g.device, dtype=g.dtype)
        return g

    def _batch(self) -> torch.Tensor:
        """Next replay batch of ``batch_size`` pool images, drawn with replacement from the own generator."""
        if self._it is None:
            from torch.utils.data import DataLoader, RandomSampler, Subset
            sampler = RandomSampler(range(len(self.pool)), replacement=True, num_samples=1 << 31,
                                    generator=self.gen)
            # generator= also seeds the workers, so no draw is taken from the global torch RNG
            self._it = iter(DataLoader(Subset(self.train_set, self.pool), batch_size=self.batch_size,
                                       sampler=sampler, num_workers=self.num_workers, generator=self.gen,
                                       persistent_workers=self.num_workers > 0))
        x = next(self._it)[0]
        return x.to(self.device, non_blocking=True)

    def replay_loss(self, x: torch.Tensor) -> torch.Tensor:
        """``mean_b ||f_theta(x_b) - f_theta0(x_b)||^2`` on logits, both models in eval mode."""
        was_training = self.student.training
        self.student.eval()
        try:
            with torch.no_grad():
                target = self.teacher(x)
            out = self.student(x)
        finally:
            self.student.train(was_training)
        return (out.float() - target.float()).pow(2).sum(dim=1).mean()

    def apply(self) -> Dict[str, float]:
        """Replace ``p.grad`` (= g_u of the base method) by g_u + lambda * g_r. Call right before optimizer.step()."""
        named = self._named_params()
        g_u = [self._mask(n, p.grad.detach().clone()) if p.grad is not None else torch.zeros_like(p)
               for n, p in named]
        for _, p in named:
            p.grad = None
        x = self._batch()
        loss_r = 0.0
        for chunk in x.split(self.micro_batch):       # sum of chunk means weighted by size = full-batch mean
            part = self.replay_loss(chunk) * (len(chunk) / len(x))
            part.backward()
            loss_r += float(part.detach())
        g_r = [self._mask(n, p.grad.detach()) if p.grad is not None else torch.zeros_like(p) for n, p in named]
        info = self.balancer.weight(_norm(g_u), _norm(g_r))
        lam = info["lambda"]
        for (_, p), gu, gr in zip(named, g_u, g_r):
            p.grad = (gu + lam * gr).to(dtype=p.dtype)
        self.steps += 1
        rec = {"step": self.steps, "loss_r": loss_r, "norm_u": info["norm_u"], "norm_r": info["norm_r"],
               "norm_ref": info["norm_ref"], "lambda": lam}
        self.history.append(rec)
        return rec

    def describe(self) -> Dict[str, object]:
        return {"batch": self.batch_size, "micro_batch": self.micro_batch, "beta": self.beta,
                "pool_size": len(self.pool), "masked": self.grad_mask is not None,
                "target": "frozen initial model, logits, eval mode"}

    def save(self, run_dir) -> None:
        """Write ``<run_dir>/grip_stats.json`` (configuration and per-step lambda, norms, replay loss)."""
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / "grip_stats.json").write_text(json.dumps({"config": self.describe(),
                                                                    "steps": self.history}))


class GripOptimizer:
    """Wrap an optimizer so that every ``step()`` first applies GRIP to the gradients.

    Lets training loops that call ``optimizer.step()`` themselves (SCRUB's ``train_distill``) run unchanged:
    everything else (``param_groups``, ``state``, ``zero_grad``, the LR schedule) is the wrapped optimizer's.
    """

    def __init__(self, optimizer, grip: GRIP) -> None:
        self.__dict__["_opt"] = optimizer
        self.__dict__["_grip"] = grip

    def step(self, closure=None):
        self._grip.apply()
        return self._opt.step(closure) if closure is not None else self._opt.step()

    def __getattr__(self, name):
        return getattr(self._opt, name)

    def __setattr__(self, name, value):
        setattr(self._opt, name, value)

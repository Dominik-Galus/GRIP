"""Per-step evaluation of classifier unlearning: retain and forget top-1 accuracy after every optimizer step.

    evaluator = ClassifierEvaluator.from_split("runs/salun_seed2022", split, train_set, test_set)
    evaluator.maybe_eval(0, model)            # before the first update: a_0 and phi_0
    for step in range(1, T + 1):
        ...  # the method's update (optionally with GRIP)
        evaluator.maybe_eval(step, model)     # right after the step-th optimizer step
    evaluator.finalize()

Every evaluation puts the model in eval mode, takes the argmax of the logits over a fixed set of images (the same
images at every step) and restores the previous mode. Writes ``config.json`` at construction,
``trajectory.jsonl`` (one JSON row per evaluated step) and ``summary.json`` (``stability_gap.metrics_cls``).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from .split import Split

EVAL_BATCH = 256


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader) -> float:
    """Top-1 accuracy of ``model`` (eval mode) on ``loader``; the last element of a batch is the label."""
    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        inputs = [t.to(device) for t in batch[:-1]]
        label = batch[-1].to(device)
        pred = model(*inputs).argmax(dim=1)
        correct += (label == pred).sum().item()
        total += label.numel()
    if was_training:
        model.train()
    return correct / total


class ClassifierEvaluator:
    """Retain accuracy on each of ``retain_sets`` (the first one is ``retain_acc``) and forget accuracy.

    ``retain_sets``: ``{split name: dataset}``, e.g. ``{"test": retained test images}``; ``forget_set``: the
    images to forget (class-wise: test images of the class; random: the forgotten training images).
    """

    def __init__(self, output_dir, retain_sets: Mapping[str, Dataset], forget_set: Optional[Dataset],
                 batch_size: int = EVAL_BATCH, eval_every: int = 1, tau: float = 1.3,
                 config: Optional[Mapping[str, object]] = None, num_workers: int = 0) -> None:
        if not retain_sets:
            raise ValueError("at least one retain evaluation set is needed")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.eval_every = int(eval_every)
        self.tau = float(tau)
        self.primary = next(iter(retain_sets))
        self.retain_loaders = {name: DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
                               for name, ds in retain_sets.items()}
        self.forget_loader = (None if forget_set is None else
                              DataLoader(forget_set, batch_size=batch_size, shuffle=False, num_workers=num_workers))
        self.rows: List[Dict[str, object]] = []
        self.trajectory_path = self.output_dir / "trajectory.jsonl"
        self.trajectory_path.write_text("")
        cfg = {"retain_splits": list(retain_sets), "primary_retain_split": self.primary,
               "n_retain_eval": {k: len(v) for k, v in retain_sets.items()},
               "n_forget_eval": 0 if forget_set is None else len(forget_set),
               "eval_batch_size": int(batch_size), "eval_every": self.eval_every, "tau_pp": self.tau}
        cfg.update(dict(config or {}))
        (self.output_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))

    @classmethod
    def from_split(cls, output_dir, split: Split, train_set: Dataset, test_set: Dataset,
                   config: Optional[Mapping[str, object]] = None, **kwargs) -> "ClassifierEvaluator":
        """Evaluator on the evaluation sets of ``split`` (``train_set``/``test_set``: the full datasets)."""
        sets = {"train": train_set, "test": test_set}
        retain = {name: Subset(sets[name], idx) for name, idx in split.retain_eval.items()}
        forget = Subset(sets[split.forget_eval_split], split.forget_eval)
        cfg = {"split": split.describe()}
        cfg.update(dict(config or {}))
        return cls(output_dir, retain, forget, config=cfg, **kwargs)

    def maybe_eval(self, step: int, model: nn.Module) -> Optional[Dict[str, object]]:
        """Evaluate iff ``step % eval_every == 0``; ``step`` = optimizer updates done so far."""
        if step % self.eval_every != 0:
            return None
        t0 = time.time()
        row: Dict[str, object] = {"step": int(step)}
        for name, loader in self.retain_loaders.items():
            row[f"retain_acc_{name}"] = accuracy(model, loader)
        row["retain_acc"] = row[f"retain_acc_{self.primary}"]
        if self.forget_loader is not None:
            row["forget_acc"] = accuracy(model, self.forget_loader)
        row["wall_s"] = round(time.time() - t0, 3)
        self.rows.append(row)
        with self.trajectory_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def finalize(self, last_step: Optional[int] = None) -> Dict[str, object]:
        """Stability-gap metrics of this run (own erasure target for RC), written to ``summary.json``."""
        from ..metrics_cls import run_metrics

        summary = run_metrics(self.rows, tau_pp=self.tau) if self.rows else {}
        summary["last_step"] = int(last_step) if last_step is not None else (
            int(self.rows[-1]["step"]) if self.rows else None)
        (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

"""Continual evaluation of classifier unlearning (retain and forget accuracy after every optimizer step).

``build_split``: the forget/retain split and fixed evaluation sets of the paper (class-wise and random forgetting).
``ClassifierEvaluator``: per-step evaluation writing ``trajectory.jsonl``; metrics in ``stability_gap.metrics_cls``.
"""
from __future__ import annotations

from .evaluator import ClassifierEvaluator, accuracy
from .split import Split, build_split

__all__ = ["ClassifierEvaluator", "Split", "accuracy", "build_split"]

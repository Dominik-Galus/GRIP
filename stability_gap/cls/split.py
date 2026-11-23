"""Forget/retain split and evaluation sets of the classifier experiments.

Two cases:

* ``class`` (class-wise forgetting): the forget set is every training image of ``forget_class``; forget accuracy
  is measured on the test images of that class, retain accuracy on the test images of the retained classes.
* ``random`` (random-subset forgetting): from every class a random ``round(forget_ratio * n_class)`` training
  images are forgotten (stratified); forget accuracy is measured on these images, retain accuracy on the retained
  training images.

``eval_subset > 0`` caps every evaluation set at ``min(eval_subset, len(set))`` images, drawn once with the same
generator, so the sets are fixed for the whole run. All draws come from ``random.Random(seed)`` in a fixed order
(forget images class by class in order of first appearance, then each retain evaluation set in the order of
``retain_splits``, then the forget evaluation set), so a seed reproduces the split exactly.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

CASES = ("class", "random")
SPLITS = ("train", "test")
# Paper protocol: class-wise forgetting scores retain accuracy on the retained test images, random forgetting on
# the retained training images.
DEFAULT_RETAIN_SPLIT = {"class": ("test",), "random": ("train",)}


@dataclass
class Split:
    """Indices of one forget/retain split. ``train_*`` index the training set; ``retain_eval[name]`` indexes the
    ``name`` split (``train`` or ``test``); ``forget_eval`` indexes ``forget_eval_split``."""

    case: str
    seed: int
    train_forget: List[int]
    train_retain: List[int]
    retain_eval: Dict[str, List[int]] = field(default_factory=dict)
    forget_eval: List[int] = field(default_factory=list)
    forget_eval_split: str = "test"

    def describe(self) -> Dict[str, object]:
        return {"case": self.case, "seed": self.seed, "n_train_forget": len(self.train_forget),
                "n_train_retain": len(self.train_retain),
                "n_retain_eval": {k: len(v) for k, v in self.retain_eval.items()},
                "n_forget_eval": len(self.forget_eval), "forget_eval_split": self.forget_eval_split}


def build_split(train_labels: Sequence[int], test_labels: Sequence[int], case: str, forget_class: int = 0,
                forget_ratio: float = 0.1, seed: int = 0, eval_subset: int = 0,
                retain_splits: Optional[Sequence[str]] = None) -> Split:
    """Forget/retain split and evaluation sets for ``case`` (``class`` or ``random``).

    ``retain_splits``: splits on which retain accuracy is measured, the first one is the primary metric
    (default: ``("test",)`` for ``class``, ``("train",)`` for ``random``).
    """
    if case not in CASES:
        raise ValueError(f"case must be one of {CASES}, got {case!r}")
    splits = tuple(retain_splits) if retain_splits else DEFAULT_RETAIN_SPLIT[case]
    for s in splits:
        if s not in SPLITS:
            raise ValueError(f"retain split must be one of {SPLITS}, got {s!r}")
    if len(set(splits)) != len(splits):
        raise ValueError(f"duplicate retain split in {splits}")
    train_labels = [int(y) for y in train_labels]
    test_labels = [int(y) for y in test_labels]
    rng = random.Random(seed)
    retain_eval: Dict[str, List[int]] = {}

    if case == "class":
        train_forget = [i for i, y in enumerate(train_labels) if y == forget_class]
        train_retain = [i for i, y in enumerate(train_labels) if y != forget_class]
        for s in splits:
            retain_eval[s] = (train_retain if s == "train"
                              else [i for i, y in enumerate(test_labels) if y != forget_class])
        forget_eval_split = "test"
        forget_eval = [i for i, y in enumerate(test_labels) if y == forget_class]
    else:
        by_class: Dict[int, List[int]] = {}
        for i, y in enumerate(train_labels):
            by_class.setdefault(y, []).append(i)
        forget_set = set()
        for indices in by_class.values():
            forget_set.update(rng.sample(indices, round(forget_ratio * len(indices))))
        train_forget = sorted(forget_set)
        train_retain = [i for i in range(len(train_labels)) if i not in forget_set]
        for s in splits:
            retain_eval[s] = train_retain if s == "train" else list(range(len(test_labels)))
        forget_eval_split = "train"
        forget_eval = train_forget

    if eval_subset != 0:
        retain_eval = {s: rng.sample(idx, min(eval_subset, len(idx))) for s, idx in retain_eval.items()}
        forget_eval = rng.sample(forget_eval, min(eval_subset, len(forget_eval)))

    return Split(case=case, seed=int(seed), train_forget=list(train_forget), train_retain=list(train_retain),
                 retain_eval={s: list(v) for s, v in retain_eval.items()}, forget_eval=list(forget_eval),
                 forget_eval_split=forget_eval_split)

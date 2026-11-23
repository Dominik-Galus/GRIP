"""Tests of stability_gap.cls.split (forget/retain split and evaluation sets)."""
from __future__ import annotations

import random

import pytest

from stability_gap.cls.split import build_split

TRAIN = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0]      # class 0: 6 images, classes 1 and 2: 4 each
TEST = [2, 0, 1, 0, 2, 1]


def reference(train, test, case, forget_class, forget_ratio, seed, eval_subset, retain_splits):
    """The split of the paper's runs, written out step by step (one shared random.Random(seed))."""
    rng = random.Random(seed)
    evals = {}
    if case == "class":
        tf = [i for i, y in enumerate(train) if y == forget_class]
        tr = [i for i, y in enumerate(train) if y != forget_class]
        for s in retain_splits:
            evals[s] = tr if s == "train" else [i for i, y in enumerate(test) if y != forget_class]
        fe = [i for i, y in enumerate(test) if y == forget_class]
    else:
        by_class = {}
        for i, y in enumerate(train):
            by_class.setdefault(y, []).append(i)
        fs = set()
        for idx in by_class.values():
            fs.update(rng.sample(idx, round(forget_ratio * len(idx))))
        tf = sorted(fs)
        tr = [i for i in range(len(train)) if i not in fs]
        for s in retain_splits:
            evals[s] = tr if s == "train" else list(range(len(test)))
        fe = tf
    if eval_subset != 0:
        evals = {s: rng.sample(idx, min(eval_subset, len(idx))) for s, idx in evals.items()}
        fe = rng.sample(fe, min(eval_subset, len(fe)))
    return tf, tr, evals, fe


def test_class_case_by_hand():
    s = build_split(TRAIN, TEST, "class", forget_class=1, seed=5)
    assert s.train_forget == [1, 4, 7, 10]
    assert s.train_retain == [0, 2, 3, 5, 6, 8, 9, 11, 12, 13]
    assert s.retain_eval == {"test": [0, 1, 3, 4]}       # retained test images (paper default for class)
    assert s.forget_eval == [2, 5] and s.forget_eval_split == "test"


def test_random_case_is_stratified_and_disjoint():
    s = build_split(TRAIN, TEST, "random", forget_ratio=0.5, seed=1)
    per_class = {c: sum(1 for i in s.train_forget if TRAIN[i] == c) for c in (0, 1, 2)}
    assert per_class == {0: 3, 1: 2, 2: 2}
    assert sorted(s.train_forget + s.train_retain) == list(range(len(TRAIN)))
    assert s.forget_eval == s.train_forget and s.forget_eval_split == "train"
    assert s.retain_eval == {"train": s.train_retain}     # retained training images (paper default for random)


def test_python_rounding_of_the_class_quota():
    # round(0.25 * 6) = round(1.5) = 2 and round(0.25 * 10) = round(2.5) = 2 (round half to even)
    labels = [0] * 6 + [1] * 10
    s = build_split(labels, [0, 1], "random", forget_ratio=0.25, seed=0)
    assert sum(1 for i in s.train_forget if labels[i] == 0) == 2
    assert sum(1 for i in s.train_forget if labels[i] == 1) == 2


def test_random_draws_by_hand():
    s = build_split(TRAIN, TEST, "random", forget_ratio=0.5, seed=7, eval_subset=3)
    rng = random.Random(7)
    forget = set(rng.sample([0, 3, 6, 9, 12, 13], 3)) | set(rng.sample([1, 4, 7, 10], 2)) \
        | set(rng.sample([2, 5, 8, 11], 2))
    retain = [i for i in range(14) if i not in forget]
    assert s.train_forget == sorted(forget) and s.train_retain == retain
    assert s.retain_eval == {"train": rng.sample(retain, 3)}
    assert s.forget_eval == rng.sample(sorted(forget), 3)


@pytest.mark.parametrize("case", ["class", "random"])
@pytest.mark.parametrize("eval_subset", [0, 2, 5, 100])
@pytest.mark.parametrize("splits", [None, ("train",), ("test",), ("train", "test"), ("test", "train")])
@pytest.mark.parametrize("seed", [0, 2022])
def test_matches_reference(case, eval_subset, splits, seed):
    g = random.Random(seed + 1)
    train = [g.randrange(5) for _ in range(60)]
    test = [g.randrange(5) for _ in range(25)]
    eff = splits or (("test",) if case == "class" else ("train",))
    tf, tr, evals, fe = reference(train, test, case, 3, 0.3, seed, eval_subset, eff)
    s = build_split(train, test, case, forget_class=3, forget_ratio=0.3, seed=seed, eval_subset=eval_subset,
                    retain_splits=splits)
    assert (s.train_forget, s.train_retain, s.retain_eval, s.forget_eval) == (tf, tr, evals, fe)
    assert list(s.retain_eval) == list(eff)
    if eval_subset:
        assert all(len(v) == min(eval_subset, len(evals[k])) for k, v in s.retain_eval.items())


def test_same_seed_same_split_and_numpy_labels():
    np = pytest.importorskip("numpy")
    a = build_split(TRAIN, TEST, "random", forget_ratio=0.3, seed=3, eval_subset=4)
    b = build_split(np.array(TRAIN), np.array(TEST), "random", forget_ratio=0.3, seed=3, eval_subset=4)
    assert a == b


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        build_split(TRAIN, TEST, "other")
    with pytest.raises(ValueError):
        build_split(TRAIN, TEST, "class", retain_splits=("val",))
    with pytest.raises(ValueError):
        build_split(TRAIN, TEST, "class", retain_splits=("test", "test"))

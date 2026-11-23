"""Tests of stability_gap.cls.evaluator on a tiny fixed classifier."""
from __future__ import annotations

import json

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from stability_gap.cls import ClassifierEvaluator, accuracy, build_split


class OneHot(Dataset):
    """Image i is the one-hot vector of ``shown[i]``, labelled ``labels[i]``; an identity net predicts ``shown``."""

    def __init__(self, shown, labels, k=3):
        self.x = torch.eye(k)[torch.tensor(shown)]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.x[i], self.labels[i]


def identity_net(k=3, dropout=False):
    lin = nn.Linear(k, k, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.eye(k))
    return nn.Sequential(lin, nn.Dropout(0.9)) if dropout else nn.Sequential(lin)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_accuracy_by_hand_and_mode_restored():
    data = OneHot([0, 1, 2, 0, 1], [0, 1, 1, 0, 2])          # 3 of 5 correct
    m = identity_net(dropout=True)
    m.train()
    from torch.utils.data import DataLoader
    assert accuracy(m, DataLoader(data, batch_size=2)) == pytest.approx(0.6)   # eval mode: dropout off
    assert m.training
    m.eval()
    accuracy(m, DataLoader(data, batch_size=2))
    assert not m.training


def test_class_split_rows_config_and_summary(tmp_path):
    # train labels drive the split; class 1 is forgotten
    train = OneHot([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2])
    test = OneHot([0, 1, 2, 2, 1, 0], [0, 1, 2, 1, 1, 2])
    split = build_split(train.labels, test.labels, "class", forget_class=1, seed=0)
    assert split.retain_eval == {"test": [0, 2, 5]} and split.forget_eval == [1, 3, 4]
    ev = ClassifierEvaluator.from_split(tmp_path, split, train, test, batch_size=2, config={"method": "toy"})
    m = identity_net()
    row = ev.maybe_eval(0, m)
    # retained test images 0, 2, 5: shown 0, 2, 0 vs labels 0, 2, 2 -> 2/3; forget images 1, 3, 4: 1, 2, 1 vs 1, 1, 1
    assert row["retain_acc"] == pytest.approx(2 / 3) and row["retain_acc_test"] == row["retain_acc"]
    assert row["forget_acc"] == pytest.approx(2 / 3)
    with torch.no_grad():                                     # "unlearn" class 1: never predict it
        m[0].weight[1] = -10.0
    ev.maybe_eval(1, m)
    rows = read_rows(tmp_path / "trajectory.jsonl")
    assert [r["step"] for r in rows] == [0, 1]
    assert rows[1]["forget_acc"] == 0.0 and rows[1]["retain_acc"] == pytest.approx(2 / 3)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["method"] == "toy" and cfg["primary_retain_split"] == "test"
    assert cfg["n_retain_eval"] == {"test": 3} and cfg["n_forget_eval"] == 3
    assert cfg["split"]["case"] == "class"
    summary = ev.finalize()
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    assert summary["MTF"] == pytest.approx(0.0) and summary["phi_T"] == 0.0 and summary["UA"] == 100.0
    assert summary["last_step"] == 1


def test_random_split_scores_training_images_and_eval_every(tmp_path):
    labels = [0, 1, 2] * 4
    train = OneHot(labels, labels)                            # identity net: every training image correct
    test = OneHot([0, 1, 2], [1, 1, 1])
    split = build_split(train.labels, test.labels, "random", forget_ratio=0.25, seed=4,
                        retain_splits=("train", "test"))
    ev = ClassifierEvaluator.from_split(tmp_path, split, train, test, eval_every=2)
    m = identity_net()
    assert ev.maybe_eval(1, m) is None
    row = ev.maybe_eval(2, m)
    assert row["retain_acc"] == row["retain_acc_train"] == 1.0
    assert row["retain_acc_test"] == pytest.approx(1 / 3)
    assert row["forget_acc"] == 1.0
    assert len(read_rows(tmp_path / "trajectory.jsonl")) == 1


def test_trajectory_is_reset_and_needs_a_retain_set(tmp_path):
    (tmp_path / "trajectory.jsonl").write_text('{"step": 5}\n')
    data = OneHot([0], [0])
    ClassifierEvaluator(tmp_path, {"train": data}, None)
    assert (tmp_path / "trajectory.jsonl").read_text() == ""
    with pytest.raises(ValueError):
        ClassifierEvaluator(tmp_path, {}, data)

"""CPU tests of grip.classification (GRIP for classifiers)."""
from __future__ import annotations

import argparse
import copy
import json
import math

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from grip.classification import GRIP, GripOptimizer, add_grip_args, heldout_pool_indices
from stability_gap.cls import Split


class Toy(Dataset):
    def __init__(self, n=64, d=6, k=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, d, generator=g)
        self.labels = torch.randint(k, (n,), generator=g).tolist()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.labels[i]


def net(bn=False):
    torch.manual_seed(1)
    layers = [nn.Linear(6, 8)] + ([nn.BatchNorm1d(8)] if bn else []) + [nn.ReLU(), nn.Linear(8, 4)]
    return nn.Sequential(*layers)


def make(student, data, batch=8, mask=None, workers=0, micro_batch=32):
    teacher = copy.deepcopy(student)
    return GRIP(student, teacher, data, list(range(len(data))), batch, torch.device("cpu"), seed=3,
                grad_mask=mask, num_workers=workers, micro_batch=micro_batch)


def base_grad(model, data):
    model.zero_grad()
    x = data.x[:16]
    y = torch.tensor(data.labels[:16])
    nn.functional.cross_entropy(model(x), y).backward()
    return [p.grad.clone() for p in model.parameters()]


def gnorm(gs):
    return math.sqrt(sum(float(g.pow(2).sum()) for g in gs))


def perturb(model, scale=0.05):
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn_like(p))


def test_defaults_match_the_paper():
    m = net()
    grip = GRIP(m, copy.deepcopy(m), Toy(), range(64))
    assert grip.describe()["batch"] == 128 and grip.describe()["micro_batch"] == 32
    assert grip.beta == 0.9 and grip.device == torch.device("cpu")
    ns = argparse.ArgumentParser()
    add_grip_args(ns)
    a = ns.parse_args([])
    assert (a.grip, a.grip_batch, a.grip_micro_batch, a.grip_beta, a.grip_pool) == (False, 128, 32, 0.9, "heldout")


def test_zero_replay_at_theta0_leaves_base_gradient():
    data, m = Toy(), net(bn=False)
    m.train()
    grip = make(m, data)
    gu = base_grad(m, data)
    rec = grip.apply()
    assert rec["loss_r"] == 0.0 and rec["lambda"] == 0.0
    for p, g in zip(m.parameters(), gu):
        assert torch.equal(p.grad, g)


def test_bn_running_stats_drift_is_seen_at_first_step():
    data, m = Toy(), net(bn=True)
    m.train()
    grip = make(m, data)                        # teacher = theta_0 before the base method's first forward
    base_grad(m, data)                          # train-mode forward moves BN running statistics
    assert grip.apply()["loss_r"] > 0.0


def test_combination_and_ema():
    data, m = Toy(), net()
    grip = make(m, data)
    perturb(m)                                  # move the student away from theta_0 so g_r != 0
    norms = []
    for step in range(2):
        gu = base_grad(m, data)
        norms.append(gnorm(gu))
        rec = grip.apply()
        lam = rec["lambda"]
        ref = norms[0] if step == 0 else 0.9 * norms[0] + 0.1 * norms[1]
        assert rec["norm_ref"] == pytest.approx(ref, rel=1e-6)
        assert grip.ema == pytest.approx(ref, rel=1e-6)
        assert lam == pytest.approx(ref / rec["norm_r"], rel=1e-6)
        # p.grad - g_u is lambda * g_r with ||lambda g_r|| = N_u
        assert gnorm([p.grad - g for p, g in zip(m.parameters(), gu)]) == pytest.approx(ref, rel=1e-5)
    assert [h["step"] for h in grip.history] == [1, 2]


def test_replay_gradient_is_the_mse_gradient_on_the_replay_batch():
    data, m = Toy(), net()
    grip = make(m, data, batch=8)
    teacher = copy.deepcopy(grip.teacher)
    perturb(m)
    x = make(net(), data, batch=8)._batch()     # same seed, so the same first replay batch
    probe = copy.deepcopy(m)
    probe.zero_grad()
    ((probe(x) - teacher(x)) ** 2).sum(dim=1).mean().backward()
    g_r = [p.grad.clone() for p in probe.parameters()]
    gu = base_grad(m, data)
    rec = grip.apply()
    for p, u, r in zip(m.parameters(), gu, g_r):
        assert torch.allclose(p.grad, u + rec["lambda"] * r, rtol=1e-5, atol=1e-7)
    assert rec["norm_r"] == pytest.approx(gnorm(g_r), rel=1e-5)


def test_global_rng_untouched_and_bn_stats_and_mode():
    data, m = Toy(), net(bn=True)
    grip = make(m, data, workers=0)
    with torch.no_grad():
        m[0].weight.add_(0.1)
    m.train()
    bn = m[1]
    before = (bn.running_mean.clone(), bn.running_var.clone(), int(bn.num_batches_tracked))
    base_grad(m, data)                          # the base method's own forward updates BN stats
    after_base = (bn.running_mean.clone(), bn.running_var.clone(), int(bn.num_batches_tracked))
    assert not torch.equal(before[0], after_base[0])
    state = torch.get_rng_state()
    grip.apply()
    assert torch.equal(state, torch.get_rng_state())   # base method's random draws unchanged
    assert torch.equal(bn.running_mean, after_base[0]) and torch.equal(bn.running_var, after_base[1])
    assert int(bn.num_batches_tracked) == after_base[2]
    assert m.training


def test_rng_untouched_with_workers():
    data, m = Toy(), net()
    grip = make(m, data, workers=2)
    with torch.no_grad():
        m[0].weight.add_(0.1)
    base_grad(m, data)
    state = torch.get_rng_state()
    grip.apply()
    grip.apply()
    assert torch.equal(state, torch.get_rng_state())


def test_replay_batches_reproducible():
    data = Toy()
    a, b = make(net(), data), make(net(), data)
    assert torch.equal(a._batch(), b._batch()) and torch.equal(a._batch(), b._batch())


def test_mask_applies_to_both_gradients():
    data, m = Toy(), net()
    mask = {n: (torch.rand_like(p) > 0.5).float() for n, p in m.named_parameters()}
    grip = make(m, data, mask=mask)
    perturb(m)
    base_grad(m, data)
    for n, p in m.named_parameters():           # SalUn masks g_u before the step
        p.grad *= mask[n]
    rec = grip.apply()
    assert rec["lambda"] > 0
    for n, p in m.named_parameters():
        assert torch.all(p.grad[mask[n] == 0] == 0)


def test_mask_is_applied_before_the_norms():
    data, m = Toy(), net()
    mask = {n: torch.zeros_like(p) for n, p in m.named_parameters()}
    first = next(iter(mask))
    mask[first][0] = 1.0                        # only one row of the first weight may move
    grip = make(m, data, mask=mask)
    perturb(m)
    gu = base_grad(m, data)
    rec = grip.apply()
    masked_u = [g * mask[n] for (n, _), g in zip(m.named_parameters(), gu)]
    assert rec["norm_u"] == pytest.approx(gnorm(masked_u), rel=1e-6)


def test_optimizer_wrapper_delegates():
    data, m = Toy(), net()
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
    wrapped = GripOptimizer(opt, make(m, data))
    for g in wrapped.param_groups:
        g["lr"] = 0.05
    assert opt.param_groups[0]["lr"] == 0.05
    base_grad(m, data)
    w0 = m[0].weight.detach().clone()
    wrapped.step()
    assert wrapped._grip.steps == 1 and not torch.equal(w0, m[0].weight)
    wrapped.zero_grad()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in m.parameters())


def _split(retain, forget, eval_train, eval_test=True):
    ev = {"train": list(eval_train)}
    if eval_test:
        ev["test"] = list(range(10))
    return Split(case="random", seed=0, train_forget=list(forget), train_retain=list(retain), retain_eval=ev,
                 forget_eval=list(forget), forget_eval_split="train")


def test_heldout_pool():
    split = _split(range(4, 20), [0, 1, 2, 3], [4, 5, 6])
    assert heldout_pool_indices(split) == list(range(7, 20))
    assert heldout_pool_indices(split, "retain_train") == list(range(4, 20))
    with pytest.raises(ValueError):
        heldout_pool_indices(_split(range(4, 20), [0, 1, 2, 3], range(4, 20)))
    with pytest.raises(ValueError):
        heldout_pool_indices(split, "nope")


def test_test_split_evaluator_leaves_the_whole_retain_pool():
    split = Split(case="class", seed=0, train_forget=[0, 1], train_retain=[2, 3, 4],
                  retain_eval={"test": [0, 1, 2]}, forget_eval=[5], forget_eval_split="test")
    assert heldout_pool_indices(split) == [2, 3, 4]


@pytest.mark.parametrize("bn", [False, True])
def test_micro_batches_give_the_full_batch_gradient(bn):
    data = Toy()
    grads, losses = [], []
    for micro in (16, 5):                       # one chunk vs uneven chunks of the same 16 replay images
        m = net(bn=bn)
        m.train()
        teacher = copy.deepcopy(m)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(p.numel())))
        grip = GRIP(m, teacher, data, list(range(len(data))), 16, torch.device("cpu"), seed=3,
                    micro_batch=micro, num_workers=0)
        base_grad(m, data)
        rec = grip.apply()
        losses.append(rec["loss_r"])
        grads.append([p.grad.clone() for p in m.parameters()])
        assert grip.describe()["micro_batch"] == micro
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)
    for a, b in zip(*grads):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("micro", [0, 64, 200])
def test_micro_batch_is_clamped_to_the_batch(micro):
    m = net()
    grip = GRIP(m, copy.deepcopy(m), Toy(), range(64), batch_size=16, micro_batch=micro, num_workers=0)
    assert grip.micro_batch == 16


def test_save_writes_stats(tmp_path):
    data, m = Toy(), net()
    grip = make(m, data)
    perturb(m)
    base_grad(m, data)
    grip.apply()
    grip.save(tmp_path)
    stats = json.loads((tmp_path / "grip_stats.json").read_text())
    assert stats["config"]["pool_size"] == 64 and len(stats["steps"]) == 1

"""CPU tests of grip.core (the norm-balanced combination)."""
from __future__ import annotations

import math

import pytest
import torch

from grip.core import NormBalancer, global_norm


def test_global_norm_matches_concatenation():
    a, b = torch.tensor([3.0, 0.0]), torch.tensor([[4.0]])
    assert global_norm([a, None, b]) == pytest.approx(5.0)
    assert global_norm([None]) == 0.0


def test_lambda_uses_ema_of_unlearning_norm():
    bal = NormBalancer(beta=0.9)
    first = bal.weight(norm_u=2.0, norm_r=4.0)
    assert first["lambda"] == pytest.approx(0.5)
    second = bal.weight(norm_u=12.0, norm_r=1.0)
    assert second["norm_ref"] == pytest.approx(0.9 * 2.0 + 0.1 * 12.0)
    assert second["lambda"] == pytest.approx(3.0)


def test_zero_replay_gradient_leaves_base_gradient():
    bal = NormBalancer()
    g_u = [torch.tensor([1.0, 2.0])]
    out, info = bal.combine(g_u, [torch.zeros(2)])
    assert info["lambda"] == 0.0
    assert torch.equal(out[0], g_u[0])


def test_apply_in_place_gives_replay_term_of_norm_n_u():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(5))
    v = torch.nn.Parameter(torch.randn(3))
    (w.sum() * 3).backward()                      # g_u
    g_u = [w.grad.clone(), torch.zeros(3)]
    target = torch.randn(3)

    def replay():
        ((v - target) ** 2).sum().backward()
        return {"loss_r": 1.0}

    bal = NormBalancer()
    info = bal.apply([w, v], replay)
    assert info["loss_r"] == 1.0
    assert torch.equal(w.grad, g_u[0])            # replay has no gradient on w
    assert v.grad.norm().item() == pytest.approx(math.sqrt(5) * 3, rel=1e-6)   # ||lambda g_r|| = ||g_u||

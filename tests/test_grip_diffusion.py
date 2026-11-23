"""CPU tests of grip.diffusion with tiny fake UNet / transformer / VAE / schedulers."""
from __future__ import annotations

import copy
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from grip.diffusion import (GRIP, FluxCond, MasterAdam, PromptCache, ReplayPool, flux_transformer_forward,
                            latent_image_ids, pack_latents, unpack_latents)

RES = 32  # replay images 32 px -> 4x4 latents (fake VAE downsamples by 8)


# ------------------------------------------------------------------------------------------------ fakes
class FakeVAE(torch.nn.Module):
    def __init__(self, channels=4, dtype=torch.float32):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, channels, 8, stride=8).to(dtype)
        self.config = SimpleNamespace(scaling_factor=0.5, shift_factor=0.1)
        self.requires_grad_(False)

    @property
    def device(self):
        return self.conv.weight.device

    @property
    def dtype(self):
        return self.conv.weight.dtype

    def encode(self, x):
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=self.conv(x)))


class FakeDDPM:
    config = SimpleNamespace(num_train_timesteps=1000)
    alphas_cumprod = torch.cumprod(1 - torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2, 0)

    def add_noise(self, z, noise, t):
        a = self.alphas_cumprod[t].reshape(-1, 1, 1, 1)
        return a.sqrt() * z + (1 - a).sqrt() * noise


class FakeFlowScheduler:
    def __init__(self, num_train_timesteps=1000):
        self.config = {"num_train_timesteps": num_train_timesteps}
        self.timesteps = torch.linspace(num_train_timesteps, 1, num_train_timesteps)
        self.sigmas = self.timesteps / num_train_timesteps

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class FakeUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)
        self.text = torch.nn.Linear(8, 4)

    def forward(self, x, t, embeds):
        scale = 1 + t.float()[:, None, None, None] / 1000
        return self.conv(x) * scale + self.text(embeds.mean(1))[:, :, None, None]


class FakeTransformer(torch.nn.Module):
    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.x = torch.nn.Linear(64, 64).to(dtype)
        self.pooled = torch.nn.Linear(8, 64).to(dtype)
        self.text = torch.nn.Linear(8, 64).to(dtype)

    def forward(self, hidden_states, timestep, guidance, pooled_projections, encoder_hidden_states, txt_ids, img_ids,
                return_dict=False):
        h = self.x(hidden_states) * (1 + timestep.to(hidden_states.dtype)[:, None, None])
        h = h + self.pooled(pooled_projections)[:, None] + self.text(encoder_hidden_states).mean(1, keepdim=True)
        return (h + 0.01 * guidance.to(h.dtype)[:, None, None],)


class TextEncoder:
    """Deterministic fake text encoder that records every caption it receives."""

    def __init__(self):
        self.seen = []

    def embed(self, text):
        g = torch.Generator().manual_seed(sum(map(ord, text)) + 1)
        return torch.randn(5, 8, generator=g)

    def __call__(self, texts):
        self.seen.extend(texts)
        return torch.stack([self.embed(t) for t in texts])

    def flux(self, texts):
        embeds = self(texts).to(torch.bfloat16)
        return embeds, embeds.mean(1), torch.zeros(5, 3, dtype=torch.bfloat16)


@pytest.fixture()
def pool(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    (tmp_path / "img").mkdir()
    for i in range(6):
        Image.fromarray(rng.integers(0, 255, (40 + i, 36, 3), dtype=np.uint8)).save(tmp_path / "img" / f"{i}.png")
        rows.append({"image": f"img/{i}.png", "caption": f"an image of a thing {i % 3}"})
    manifest = tmp_path / "replay.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return ReplayPool.from_manifest(str(manifest))


def perturbed(model, scale=0.05, seed=0):
    torch.manual_seed(seed)
    student = copy.deepcopy(model).requires_grad_(True)
    with torch.no_grad():
        for p in student.parameters():
            p.add_(scale * torch.randn_like(p))
    return student


def sd_grip(pool, student, teacher, encoder=None, vae=None, **kw):
    encoder = encoder or TextEncoder()
    return GRIP(list(student.parameters()), pool, "sd", vae=vae or FakeVAE(), encode_text=encoder,
                student_forward=lambda x, t, c: student(x, t, c), teacher_forward=lambda x, t, c: teacher(x, t, c),
                noise_scheduler=FakeDDPM(), resolution=RES, **{"seed": 42, **kw})


def method_backward(model, k):
    """A stand-in for the unlearning method's own backward (g_u)."""
    torch.manual_seed(100 + k)
    out = model(torch.randn(2, 4, 4, 4), torch.tensor([10, 900]), torch.randn(2, 5, 8))
    (out ** 2).mean().backward()


def capture_replay(grip):
    """Wrap ``replay_backward`` to record the replay gradient g_r of every step."""
    seen = []
    original = grip.replay_backward

    def wrapped(after=None):
        out = original(after)
        seen.append([None if p.grad is None else p.grad.detach().clone() for p in grip.params])
        return out

    grip.replay_backward = wrapped
    return seen


def norm(tensors):
    return float(torch.sqrt(sum((t.double() ** 2).sum() for t in tensors if t is not None)))


# ------------------------------------------------------------------------------------------------ tests
def test_manifest_paths_and_sampling(pool, tmp_path):
    assert len(pool) == 6 and pool.captions[0] == "an image of a thing 0"
    rng = np.random.default_rng(0)
    images, captions = pool.sample(4, rng, RES)
    assert [im.size for im in images] == [(RES, RES)] * 4 and len(set(captions)) <= 3
    images, _ = pool.sample(9, rng, RES)        # larger than the pool: with replacement
    assert len(images) == 9
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"image": "img/missing.png", "caption": "x"}) + "\n")
    with pytest.raises(FileNotFoundError):
        ReplayPool.from_manifest(str(bad))


def test_lambda_and_ema_against_hand_computation(pool):
    teacher = FakeUNet().requires_grad_(False)
    student = perturbed(teacher)
    grip = sd_grip(pool, student, teacher, beta=0.9)
    g_r_seen = capture_replay(grip)
    ema = None
    for k in range(3):
        for p in student.parameters():
            p.grad = None
        method_backward(student, k)
        g_u = [p.grad.clone() for p in student.parameters()]
        info = grip.step()
        g_r = g_r_seen[-1]
        n_u, n_r = norm(g_u), norm(g_r)
        ema = n_u if ema is None else 0.9 * ema + 0.1 * n_u
        assert info["norm_u"] == pytest.approx(n_u, rel=1e-5)
        assert info["norm_r"] == pytest.approx(n_r, rel=1e-5)
        assert info["norm_ref"] == pytest.approx(ema, rel=1e-5)
        assert info["lambda"] == pytest.approx(ema / n_r, rel=1e-5)
        for p, u, r in zip(student.parameters(), g_u, g_r):
            assert torch.allclose(p.grad, u + info["lambda"] * r, atol=1e-6)
        assert norm([info["lambda"] * r for r in g_r]) == pytest.approx(ema, rel=1e-5)


def test_replay_at_theta0_leaves_method_gradient_unchanged(pool):
    teacher = FakeUNet().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)       # theta = theta_0
    grip = sd_grip(pool, student, teacher)
    method_backward(student, 0)
    g_u = [p.grad.clone() for p in student.parameters()]
    info = grip.step()
    assert info["rg_loss"] == 0.0 and info["norm_r"] == 0.0 and info["lambda"] == 0.0
    assert all(torch.equal(p.grad, u) for p, u in zip(student.parameters(), g_u))


@pytest.mark.parametrize("micro", [1, 3])
def test_micro_batches_add_up_to_the_full_batch(pool, micro):
    teacher = FakeUNet().requires_grad_(False)
    grads, losses = [], []
    for m in (8, micro):
        student = perturbed(teacher)
        grip = sd_grip(pool, student, teacher, batch_size=8, micro_batch=m)
        out = grip.replay_backward()
        grads.append([p.grad.clone() for p in student.parameters()])
        losses.append(out["rg_loss"])
    assert losses[1] == pytest.approx(losses[0], rel=1e-5)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads))


def test_global_random_generators_are_untouched(pool):
    vae, teacher = FakeVAE(), FakeUNet().requires_grad_(False)   # model construction draws globally itself
    student = copy.deepcopy(teacher).requires_grad_(True)
    with torch.no_grad():
        next(student.parameters()).add_(0.1)
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    states = random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone()
    grip = sd_grip(pool, student, teacher, vae=vae)
    for p in student.parameters():
        p.grad = torch.ones_like(p)
    grip.step()
    grip.step()
    assert random.getstate() == states[0]
    assert np.array_equal(np.random.get_state()[1], states[1])
    assert torch.equal(torch.get_rng_state(), states[2])


def test_same_seed_same_draws_and_seed_offset(pool):
    teacher = FakeUNet().requires_grad_(False)
    a = sd_grip(pool, perturbed(teacher), teacher, seed=42).draw()
    b = sd_grip(pool, perturbed(teacher), teacher, seed=42).draw()
    c = sd_grip(pool, perturbed(teacher), teacher, seed=43).draw()
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], c[0])


@pytest.mark.parametrize("frac", [0.0, 0.1, 1.0])
def test_empty_caption_fraction(pool, frac):
    teacher = FakeUNet().requires_grad_(False)
    encoder = TextEncoder()
    grip = sd_grip(pool, perturbed(teacher), teacher, encoder=encoder, uncond_frac=frac)
    counted = 0
    for _ in range(250):
        counted += grip.draw()[3]
    empty = sum(t == "" for t in encoder.seen)
    assert empty == counted and len(encoder.seen) == 250 * 8
    if frac in (0.0, 1.0):
        assert empty == frac * len(encoder.seen)
    else:
        assert abs(empty / len(encoder.seen) - frac) < 0.025


def test_mask_hook_runs_on_the_replay_gradient_before_the_norms(pool):
    teacher = FakeUNet().requires_grad_(False)
    student = perturbed(teacher)
    masks = [torch.rand_like(p) < 0.5 for p in student.parameters()]

    def apply_mask():
        for p, m in zip(student.parameters(), masks):
            if p.grad is not None:
                p.grad.mul_(m)

    grip = sd_grip(pool, student, teacher)
    g_r_seen = capture_replay(grip)
    method_backward(student, 0)
    apply_mask()                                  # the method masks g_u itself
    info = grip.step(after_replay_backward=apply_mask)
    assert info["norm_r"] == pytest.approx(norm(g_r_seen[-1]), rel=1e-5)
    for p, m in zip(student.parameters(), masks):
        assert torch.all(p.grad[~m] == 0)


def flux_grip(pool, student, teacher, master=None, encoder=None, **kw):
    encoder = encoder or TextEncoder()
    return GRIP(list(student.parameters()), pool, "flux", vae=FakeVAE(16),
                encode_text=PromptCache(encoder.flux, pool.captions),
                student_forward=lambda x, t, c: flux_transformer_forward(student, x, t, c),
                teacher_forward=lambda x, t, c: flux_transformer_forward(teacher, x, t, c),
                noise_scheduler=FakeFlowScheduler(), resolution=RES, master_params=master, **{"seed": 42, **kw})


def test_flux_batch_layout(pool):
    teacher = FakeTransformer().requires_grad_(False)
    grip = flux_grip(pool, perturbed(teacher), teacher)
    x_t, t, cond, _ = grip.draw()
    assert x_t.shape == (4, 4, 64) and x_t.dtype == torch.float32
    assert isinstance(cond, FluxCond) and cond.size == (4, 4) and cond.image_ids.shape == (4, 3)
    assert torch.equal(cond.guidance, torch.full((4,), 3.5))
    assert set(t.tolist()) <= set((FakeFlowScheduler().timesteps / 1000).tolist())
    z = torch.randn(2, 16, 4, 6)
    assert torch.equal(unpack_latents(pack_latents(z), 4, 6), z)
    assert latent_image_ids(2, 3, "cpu", torch.float32)[:, 1:].tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]


def test_flux_packing_matches_diffusers():
    try:
        from diffusers import FluxPipeline
    except Exception:                         # diffusers (with transformers) is optional for the tests
        pytest.skip("diffusers FluxPipeline not available")
    z = torch.randn(2, 16, 4, 6)
    assert torch.equal(pack_latents(z), FluxPipeline._pack_latents(z, 2, 16, 4, 6))
    assert torch.equal(unpack_latents(pack_latents(z), 4, 6), FluxPipeline._unpack_latents(pack_latents(z), 32, 48, 8))
    assert torch.equal(latent_image_ids(2, 3, "cpu", torch.bfloat16),
                       FluxPipeline._prepare_latent_image_ids(2, 2, 3, "cpu", torch.bfloat16))


def test_flux_master_weight_path(pool):
    teacher = FakeTransformer().requires_grad_(False)
    student = perturbed(teacher)
    optimizer = MasterAdam(student.parameters(), lr=1e-3)
    grip = flux_grip(pool, student, teacher, master=optimizer.master)
    g_r_seen = capture_replay(grip)
    optimizer.zero_grad()
    out = student(torch.randn(1, 4, 64).to(torch.bfloat16), torch.tensor([0.5]), torch.tensor([3.5]),
                  torch.randn(1, 8).to(torch.bfloat16), torch.randn(1, 5, 8).to(torch.bfloat16), None, None)[0]
    (out.float() ** 2).mean().backward()
    g_u = [p.grad.clone() for p in student.parameters()]
    info = grip.step()
    g_r = g_r_seen[-1]
    assert info["lambda"] == pytest.approx(norm(g_u) / norm(g_r), rel=1e-4)
    assert all(p.grad is None for p in student.parameters())
    for master, u, r in zip(optimizer.master, g_u, g_r):
        assert master.grad.dtype == torch.float32 and master.grad.device.type == "cpu"
        assert torch.equal(master.grad, u.float() + r.float() * info["lambda"])
    assert info["grad_norm"] == pytest.approx(norm([m.grad for m in optimizer.master]), rel=1e-5)
    before = [m.detach().clone() for m in optimizer.master]
    optimizer.step()
    for p, master, old in zip(student.parameters(), optimizer.master, before):
        assert not torch.equal(master, old)
        assert torch.equal(p, master.detach().to(torch.bfloat16))
        assert master.grad is None


def test_flux_teacher_equal_student_gives_zero_replay(pool):
    teacher = FakeTransformer(torch.float32).requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)
    grip = flux_grip(pool, student, teacher)
    for p in student.parameters():
        p.grad = torch.ones_like(p)
    info = grip.step()
    assert info["rg_loss"] == 0.0 and info["lambda"] == 0.0
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in student.parameters())

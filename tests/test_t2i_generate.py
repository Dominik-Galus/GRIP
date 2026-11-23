"""diffusers_generate on a fake pipeline: per-image seeds, batching independence, restored training state."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from stability_gap.t2i.generate import diffusers_generate, generation_precision, pipeline_family  # noqa: E402


class _Out:
    def __init__(self, images):
        self.images = images


class FakePipe:
    """Draws one number per image from its generator; records the call arguments and module modes."""

    def __init__(self, flux=False):
        if flux:
            self.transformer = torch.nn.Linear(2, 2)
            self.unet = None
        else:
            self.unet = torch.nn.Linear(2, 2)
        self.text_encoder = torch.nn.Linear(2, 2)
        self.safety_checker = object()
        self.device = torch.device("cpu")
        self.calls = []

    def __call__(self, prompt, generator, **kwargs):
        denoiser = self.unet if self.unet is not None else self.transformer
        self.calls.append(dict(kwargs, n=len(prompt), training=denoiser.training, checker=self.safety_checker,
                               grad=torch.is_grad_enabled()))
        images = []
        for text, g in zip(prompt, generator):
            value = int(torch.rand(1, generator=g).item() * 255)
            images.append(Image.new("RGB", (2, 2), (value, len(text) % 255, 0)))
        return _Out(images)


def test_seeds_fix_images_independently_of_batching():
    prompts, seeds = ["a", "bb", "ccc", "dddd", "e"], [11, 22, 33, 44, 11]
    pipe = FakePipe()
    one = diffusers_generate(pipe, batch_size=1, scheduler="default")(prompts, seeds)
    three = diffusers_generate(pipe, batch_size=3, scheduler="default")(prompts, seeds)
    assert [im.tobytes() for im in one] == [im.tobytes() for im in three]
    assert one[0].tobytes() != one[1].tobytes() and one[0].getpixel((0, 0))[0] == one[4].getpixel((0, 0))[0]
    assert [c["n"] for c in pipe.calls] == [1] * 5 + [3, 2]


def test_sd_defaults_and_restored_state():
    pipe = FakePipe()
    pipe.unet.train()
    checker = pipe.safety_checker
    diffusers_generate(pipe, scheduler="default")(["x"], [1])
    call = pipe.calls[-1]
    assert call["training"] is False and call["checker"] is None and call["grad"] is False
    assert (call["num_inference_steps"], call["guidance_scale"], call["height"], call["width"]) == (25, 3.0, 512, 512)
    assert "max_sequence_length" not in call
    assert pipe.unet.training and pipe.safety_checker is checker
    assert pipeline_family(pipe) == "sd"


def test_flux_defaults():
    pipe = FakePipe(flux=True)
    pipe.transformer.train()
    assert pipeline_family(pipe) == "flux"
    diffusers_generate(pipe)(["x", "y"], [1, 2])
    call = pipe.calls[-1]
    assert (call["num_inference_steps"], call["guidance_scale"], call["max_sequence_length"]) == (28, 3.5, 512)
    assert call["training"] is False and pipe.transformer.training


def test_generation_precision_restores_matmul_precision():
    before = torch.get_float32_matmul_precision()
    with generation_precision("bf16", "cpu"):
        assert torch.get_float32_matmul_precision() == "medium"
    assert torch.get_float32_matmul_precision() == before
    with pytest.raises(ValueError):
        with generation_precision("fp8", "cpu"):
            pass

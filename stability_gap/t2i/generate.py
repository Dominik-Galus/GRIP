"""Image generation for the evaluator: a ``generate(prompts, seeds) -> images`` callable for a diffusers pipeline.

:func:`diffusers_generate` wraps a live training pipeline (Stable Diffusion or FLUX). Every call:

* puts the trainable modules (``unet`` / ``transformer`` / text encoders) in eval mode, disables the safety
  checker (false positives return black images and corrupt FID), enables VAE slicing and, on Stable Diffusion,
  samples with diffusers' default SDPA attention processor and a DPM-Solver++ (2M) scheduler built from the
  pipeline's own scheduler config;
* runs the pipeline in chunks of ``batch_size`` under ``torch.no_grad`` with one ``torch.Generator`` per image,
  seeded with that image's seed, so an image depends only on (weights, prompt, seed, settings) and never on
  batching;
* restores everything afterwards (training flags, scheduler, attention processors, safety checker), so the
  training loop continues untouched.

Paper settings: SD1.5 25 steps, guidance 3.0, DPM-Solver++ (2M), 512 px; FLUX.1-dev 28 steps, guidance 3.5, the
pipeline's own flow-matching scheduler, 512 px, ``max_sequence_length`` 512. Generation runs under bf16 autocast;
the evaluator applies that (:func:`generation_precision`), not this function.
"""
from __future__ import annotations

import contextlib
from typing import Callable, Dict, List, Optional, Sequence

from PIL import Image

_TRAINABLE_ATTRS = ("unet", "transformer", "text_encoder", "text_encoder_2")
PRECISIONS = ("highest", "high", "medium", "bf16")

GenerateFn = Callable[[List[str], List[int]], List[Image.Image]]


def pipeline_family(pipe) -> str:
    """``"flux"`` for transformer pipelines, ``"sd"`` for U-Net pipelines."""
    return "flux" if getattr(pipe, "transformer", None) is not None and getattr(pipe, "unet", None) is None else "sd"


def _build_scheduler(name: str, config):
    import diffusers

    table = {"dpmpp_2m": ("DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2}),
             "ddim": ("DDIMScheduler", {}), "pndm": ("PNDMScheduler", {}), "euler": ("EulerDiscreteScheduler", {})}
    if name not in table:
        raise ValueError(f"unknown scheduler {name!r}; choose from {sorted(table)} or 'default'")
    cls_name, extra = table[name]
    return getattr(diffusers, cls_name).from_config(config, **extra)


@contextlib.contextmanager
def _sdpa_attention(unet):
    """Sample through diffusers' default ``AttnProcessor2_0``; the previous processors come back on exit."""
    if unet is None or not hasattr(unet, "set_attn_processor") or not hasattr(unet, "attn_processors"):
        yield
        return
    from diffusers.models.attention_processor import AttnProcessor2_0

    saved = dict(unet.attn_processors)
    unet.set_attn_processor(AttnProcessor2_0())
    try:
        yield
    finally:
        unet.set_attn_processor(dict(saved))


@contextlib.contextmanager
def eval_mode(pipe, family: str, scheduler: str = "default"):
    """Standard evaluation state for a pipeline; every change is reverted on exit."""
    was_training: Dict[str, bool] = {}
    for attr in _TRAINABLE_ATTRS:
        module = getattr(pipe, attr, None)
        if module is not None and hasattr(module, "training"):
            was_training[attr] = bool(module.training)
            module.eval()
    saved_checker = getattr(pipe, "safety_checker", None)
    if saved_checker is not None:
        pipe.safety_checker = None
    saved_scheduler = None
    if scheduler != "default" and family == "sd" and getattr(pipe, "scheduler", None) is not None:
        saved_scheduler = pipe.scheduler
        pipe.scheduler = _build_scheduler(scheduler, saved_scheduler.config)
    vae = getattr(pipe, "vae", None)
    was_sliced = bool(getattr(vae, "use_slicing", False))
    sliced = False
    if vae is not None and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
        sliced = True
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    try:
        with _sdpa_attention(getattr(pipe, "unet", None) if family == "sd" else None):
            yield pipe
    finally:
        if sliced and not was_sliced and hasattr(vae, "disable_slicing"):
            vae.disable_slicing()
        if saved_scheduler is not None:
            pipe.scheduler = saved_scheduler
        if saved_checker is not None:
            pipe.safety_checker = saved_checker
        for attr, training in was_training.items():
            module = getattr(pipe, attr, None)
            if module is not None and training:
                module.train()


def _pipe_device(pipe):
    import torch

    device = getattr(pipe, "device", None)
    if isinstance(device, torch.device):
        return device
    for attr in _TRAINABLE_ATTRS:
        module = getattr(pipe, attr, None)
        if module is not None and hasattr(module, "parameters"):
            for param in module.parameters():
                return param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def diffusers_generate(pipe, height: int = 512, width: int = 512, num_inference_steps: Optional[int] = None,
                       guidance_scale: Optional[float] = None, batch_size: Optional[int] = None, *,
                       family: Optional[str] = None, scheduler: Optional[str] = None,
                       max_sequence_length: Optional[int] = None, device: Optional[str] = None) -> GenerateFn:
    """A ``generate(prompts, seeds)`` callable for ``pipe`` with the paper's sampler settings.

    ``None`` arguments take the family defaults: SD 25 steps, guidance 3.0, ``"dpmpp_2m"``, batch 32; FLUX 28
    steps, guidance 3.5, the pipeline's scheduler (``"default"``), batch 8, ``max_sequence_length`` 512.
    ``family`` is detected from the pipeline when omitted. ``EvalConfig.generate_kwargs()`` returns the values
    of an evaluation config.
    """
    fam = family or pipeline_family(pipe)
    if fam not in ("sd", "flux"):
        raise ValueError(f"family must be 'sd' or 'flux', got {fam!r}")
    steps = int(num_inference_steps if num_inference_steps is not None else (28 if fam == "flux" else 25))
    guidance = float(guidance_scale if guidance_scale is not None else (3.5 if fam == "flux" else 3.0))
    batch = max(1, int(batch_size if batch_size is not None else (8 if fam == "flux" else 32)))
    sched = scheduler if scheduler is not None else ("default" if fam == "flux" else "dpmpp_2m")
    max_len = int(max_sequence_length or 512) if fam == "flux" else None

    def generate(prompts: Sequence[str], seeds: Sequence[int]) -> List[Image.Image]:
        import torch

        if len(prompts) != len(seeds):
            raise ValueError("prompts and seeds differ in length")
        if not prompts:
            return []
        gen_device = torch.device(device) if device else _pipe_device(pipe)
        images: List[Image.Image] = []
        with torch.no_grad(), eval_mode(pipe, fam, sched):
            for start in range(0, len(prompts), batch):
                chunk = list(prompts[start:start + batch])
                generators = [torch.Generator(device=gen_device).manual_seed(int(s))
                              for s in seeds[start:start + batch]]
                kwargs = dict(prompt=chunk, num_inference_steps=steps, guidance_scale=guidance, height=int(height),
                              width=int(width), generator=generators, num_images_per_prompt=1)
                if max_len is not None:
                    kwargs["max_sequence_length"] = max_len
                images.extend(pipe(**kwargs).images)
        if len(images) != len(prompts):
            raise RuntimeError(f"pipeline returned {len(images)} images for {len(prompts)} prompts")
        return images

    return generate


@contextlib.contextmanager
def generation_precision(mode: str, device_type: str = "cuda"):
    """Numeric precision of evaluation image generation only; the previous matmul precision comes back on exit.

    ``bf16``: bf16 autocast (the paper's setting); ``highest`` / ``high`` / ``medium``: fp32 weights with that
    ``torch.set_float32_matmul_precision``. Feature extractors and CLIP run outside this scope in fp32.
    """
    if mode not in PRECISIONS:
        raise ValueError(f"eval_precision must be one of {PRECISIONS}, got {mode!r}")
    import torch

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium" if mode == "bf16" else mode)
    try:
        if mode == "bf16":
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                yield
        else:
            yield
    finally:
        torch.set_float32_matmul_precision(previous)


__all__ = ["diffusers_generate", "eval_mode", "generation_precision", "pipeline_family", "PRECISIONS"]

"""GRIP for text-to-image diffusion models: Stable Diffusion (epsilon or v prediction) and FLUX (flow matching).

At every update of the base unlearning method (after its backward, before ``optimizer.step()``):

1. draw ``batch_size`` image-caption pairs from the replay pool; a fraction ``uncond_frac`` of the captions
   is replaced by the empty prompt (the unconditional branch that classifier-free guidance amplifies);
2. encode the images to latents (VAE posterior mean) and noise them as in training:
   SD: ``t`` uniform in ``[0, num_train_timesteps)``, ``x_t = scheduler.add_noise(z, eps, t)``;
   FLUX: ``sigma`` uniform over the 1,000 entries of the flow scheduler's training table (no resolution
   shift), ``x = (1 - sigma) z + sigma eps``, packed 2x2 patches, guidance embedding 3.5;
3. replay loss ``L_r = mean ||f_theta(x, c) - f_theta0(x, c)||^2``: the student's prediction regresses to the
   frozen initial model's prediction on the same noisy latent, timestep and conditioning (prediction space of
   the model: epsilon, v or flow velocity), back-propagated in micro-batches (gradients add up to the batch mean);
4. ``g = g_u + lambda g_r`` with ``lambda = EMA_beta(||g_u||) / ||g_r||`` (``grip.core.NormBalancer``).

The base method's optimizer, schedule and clipping then run unchanged on ``g``. Trainers whose bf16 device
parameters are stepped through fp32 host master weights (the paper's FLUX ESD-x runs, ``MasterAdam``) pass
``master_params``: the combination is then formed in fp32 and written to the masters' gradients.

Randomness (pair choice, empty-caption mask, noise, timesteps) comes only from
``numpy.random.default_rng(seed + SEED_OFFSET)`` and a ``torch.Generator`` seeded with the same value, never
from the global generators, so the base method's own random draws are those of a run without GRIP.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .core import EMA_BETA, NormBalancer, global_norm

SEED_OFFSET = 7919                       # GRIP streams use the method's training seed + this offset
UNCOND_FRAC = 0.1                        # rho: fraction of replay captions replaced by ""
DEFAULT_BATCH = {"sd": 8, "flux": 4}     # B of the paper (SD1.5, FLUX.1-dev)
DEFAULT_MICRO_BATCH = {"sd": 4, "flux": 1}
FLUX_GUIDANCE = 3.5                      # guidance embedding of the FLUX replay rows
KINDS = ("sd", "flux")


# ------------------------------------------------------------------------------------------- replay pool
@dataclass(frozen=True)
class ReplayPair:
    image: str      # absolute or working-directory path
    caption: str


class ReplayPool:
    """Image-caption pairs of retained concepts, disjoint from the evaluation references and forget images."""

    def __init__(self, pairs: Sequence[ReplayPair]) -> None:
        self.pairs = list(pairs)
        if not self.pairs:
            raise ValueError("the replay pool is empty")

    @classmethod
    def from_manifest(cls, path: str) -> "ReplayPool":
        """JSONL, one ``{"image": "<path relative to the manifest>", "caption": "<text>"}`` per line."""
        root = os.path.dirname(os.path.abspath(path))
        pairs = []
        with open(path) as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                image, caption = row.get("image"), row.get("caption")
                if not isinstance(image, str) or not isinstance(caption, str) or not caption.strip():
                    raise ValueError(f"{path}:{number}: need a string 'image' and a non-empty 'caption'")
                full = os.path.join(root, image)
                if not os.path.isfile(full):
                    raise FileNotFoundError(f"{path}:{number}: missing image {full}")
                pairs.append(ReplayPair(full, caption))
        return cls(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    @property
    def captions(self) -> List[str]:
        return [pair.caption for pair in self.pairs]

    def sample(self, n: int, rng: np.random.Generator, resolution: int) -> Tuple[List[Image.Image], List[str]]:
        """``n`` prepared images and their captions; with replacement only when the pool is smaller than ``n``."""
        chosen = rng.choice(len(self.pairs), size=int(n), replace=len(self.pairs) < int(n))
        images, captions = [], []
        for index in chosen:
            pair = self.pairs[int(index)]
            with Image.open(pair.image) as image:
                images.append(prepare_image(image, int(resolution)))
            captions.append(pair.caption)
        return images, captions


def prepare_image(image: Image.Image, size: int) -> Image.Image:
    """Center-crop to a square and resize to ``size`` (bicubic), as the evaluation references."""
    image = image.convert("RGB")
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    image = image.crop((left, top, left + side, top + side))
    if side != size:
        image = image.resize((size, size), Image.BICUBIC)
    return image


def pixels_from_images(images: Sequence[Image.Image], device, dtype=torch.float32) -> torch.Tensor:
    """PIL images -> (B, 3, H, W) in [-1, 1]."""
    array = np.stack([np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0 for image in images])
    return torch.from_numpy(array).permute(0, 3, 1, 2).to(device=device, dtype=dtype)


def encode_latents(vae, pixels: torch.Tensor, kind: str) -> torch.Tensor:
    """fp32 latents of ``pixels`` (posterior mean, no grad).

    ``vae`` is a diffusers ``AutoencoderKL`` (SD: ``mean * scaling_factor``; FLUX: ``(mean - shift_factor) *
    scaling_factor``, both computed in the VAE's dtype) or any callable ``pixels -> latents`` (e.g. a CompVis
    first stage: ``lambda x: model.first_stage_model.encode(x).mean * model.scale_factor``).
    """
    with torch.no_grad():
        if not hasattr(vae, "encode"):
            return vae(pixels).float()
        z = vae.encode(pixels.to(device=vae.device, dtype=vae.dtype)).latent_dist.mean
        if kind == "flux":
            z = z - vae.config.shift_factor
        return (z * vae.config.scaling_factor).float()


def make_generator(device, seed: int) -> torch.Generator:
    target = torch.device(device)
    if target.type == "cuda" and torch.cuda.is_available():
        return torch.Generator(device=target).manual_seed(int(seed))
    return torch.Generator().manual_seed(int(seed))


# ------------------------------------------------------------------------------------------------- FLUX
def pack_latents(z: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, H/2 * W/2, 4C): FLUX's 2x2 patch sequence (``FluxPipeline._pack_latents``)."""
    b, c, h, w = z.shape
    z = z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return z.reshape(b, (h // 2) * (w // 2), c * 4)


def unpack_latents(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Inverse of ``pack_latents`` for latents of ``height x width`` (``FluxPipeline._unpack_latents``)."""
    b, _, c = x.shape
    x = x.view(b, height // 2, width // 2, c // 4, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c // 4, height, width)


def latent_image_ids(height: int, width: int, device, dtype) -> torch.Tensor:
    """(height * width, 3) positions of the packed patches (``FluxPipeline._prepare_latent_image_ids``)."""
    ids = torch.zeros(height, width, 3)
    ids[..., 1] = ids[..., 1] + torch.arange(height)[:, None]
    ids[..., 2] = ids[..., 2] + torch.arange(width)[None, :]
    return ids.reshape(height * width, 3).to(device=device, dtype=dtype)


@dataclass
class FluxCond:
    """Conditioning of FLUX replay rows: T5 ``embeds``, CLIP ``pooled``, shared ``text_ids`` / ``image_ids``,
    per-row ``guidance`` and the unpacked latent ``size`` (h, w)."""

    embeds: torch.Tensor
    pooled: torch.Tensor
    text_ids: torch.Tensor
    image_ids: torch.Tensor
    guidance: Optional[torch.Tensor]
    size: Tuple[int, int]

    def __getitem__(self, rows: slice) -> "FluxCond":
        return FluxCond(self.embeds[rows], self.pooled[rows], self.text_ids, self.image_ids,
                        None if self.guidance is None else self.guidance[rows], self.size)


def flux_transformer_forward(transformer, x_t: torch.Tensor, timestep: torch.Tensor, cond: FluxCond,
                             dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """A diffusers ``FluxTransformer2DModel`` call on packed replay rows (inputs cast to ``dtype``, by default the
    transformer's). Returns the packed velocity prediction."""
    dtype = dtype or next(transformer.parameters()).dtype
    return transformer(hidden_states=x_t.to(dtype), timestep=timestep, guidance=cond.guidance,
                       pooled_projections=cond.pooled.to(dtype), encoder_hidden_states=cond.embeds.to(dtype),
                       txt_ids=cond.text_ids, img_ids=cond.image_ids, return_dict=False)[0]


class PromptCache:
    """FLUX prompt embeddings of every distinct replay caption and of "", encoded once (no text encoder needed
    while training). ``encode(texts) -> (embeds, pooled, text_ids)`` is the pipeline's ``encode_prompt``; rows are
    kept on ``storage`` and a call returns the rows of one draw there (GRIP moves them to its device)."""

    def __init__(self, encode: Callable, texts: Sequence[str], *, chunk: int = 8, storage: str = "cpu") -> None:
        distinct = sorted(set(str(t) for t in texts) | {""})
        self.table: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.text_ids: Optional[torch.Tensor] = None
        with torch.no_grad():
            for start in range(0, len(distinct), max(1, int(chunk))):
                batch = distinct[start:start + max(1, int(chunk))]
                embeds, pooled, text_ids = encode(list(batch))
                for index, text in enumerate(batch):
                    self.table[text] = (embeds[index:index + 1].detach().to(storage),
                                        pooled[index:index + 1].detach().to(storage))
                self.text_ids = text_ids.detach().to(storage)

    def __len__(self) -> int:
        return len(self.table)

    def __call__(self, texts: Sequence[str]):
        rows = [self.table[str(t)] for t in texts]
        return torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows]), self.text_ids


# --------------------------------------------------------------------------------------------- optimizer
class MasterAdam:
    """``torch.optim.Adam`` on fp32 host copies of bf16 device parameters (the paper's FLUX ESD-x runs).

    ``step()`` moves each device gradient to its master (unless GRIP already wrote the master's gradient),
    steps Adam on the masters and copies them back to the device parameters. No clipping.
    """

    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0) -> None:
        self.params = list(params)
        self.master = [torch.nn.Parameter(p.detach().to(device="cpu", dtype=torch.float32).clone())
                       for p in self.params]
        self.optimizer = torch.optim.Adam(self.master, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                          foreach=False)
        self.param_groups = self.optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None
        self.optimizer.zero_grad(set_to_none=True)

    def step(self) -> None:
        for p, master in zip(self.params, self.master):
            if p.grad is not None:
                master.grad = p.grad.detach().to(device="cpu", dtype=torch.float32)
                p.grad = None
        self.optimizer.step()
        with torch.no_grad():
            for p, master in zip(self.params, self.master):
                p.copy_(master)
        self.optimizer.zero_grad(set_to_none=True)


# -------------------------------------------------------------------------------------------------- GRIP
class GRIP:
    """Replay of the frozen initial model, norm-balanced against the unlearning gradient.

    Args:
        params: the trained parameters (the optimizer's, in order); on entry of ``step`` their ``.grad`` is g_u.
        pool: ``ReplayPool`` of retained image-caption pairs.
        kind: ``"sd"`` (epsilon or v prediction, DDPM-style noising) or ``"flux"`` (flow matching).
        vae: diffusers ``AutoencoderKL`` (or a callable ``pixels -> latents``, see ``encode_latents``).
        encode_text: ``list[str] -> conditioning`` (SD: text embeddings ``(B, L, D)``; FLUX:
            ``(embeds, pooled, text_ids)``, e.g. a ``PromptCache``). Called without grad.
        student_forward / teacher_forward: ``(x_t, t, cond) -> prediction`` of the trained model and of the frozen
            initial model theta_0 (called under ``torch.no_grad``; a frozen copy, or the trained module with its
            base parameters swapped in / adapters off). SD: ``x_t (B, 4, h, w)``, ``t`` integer timesteps,
            ``cond`` embeddings. FLUX: packed ``x_t (B, h/2 * w/2, 4C)``, ``t = sigma``, ``cond`` a ``FluxCond``;
            the prediction is the packed transformer output (``flux_transformer_forward``).
        noise_scheduler: SD: a diffusers ``DDPMScheduler`` (``add_noise``, ``config.num_train_timesteps``);
            FLUX: the ``FlowMatchEulerDiscreteScheduler`` of the model (its training tables are rebuilt from
            the config, so sampling calls that mutated it do not matter).
        batch_size / micro_batch: replay pairs per update / per backward pass (defaults: SD 8 / 4, FLUX 4 / 1).
        uncond_frac: rho, fraction of captions replaced by "". beta: EMA momentum of ``||g_u||``.
        seed: the base method's training seed (GRIP draws from ``seed + SEED_OFFSET``).
        device: device of the replay tensors (default: the first parameter's device).
        resolution: replay image size (the training resolution).
        master_params: fp32 masters of ``params`` (``MasterAdam.master``): g is formed in fp32 on the host and
            written to ``master.grad``; ``params`` carry no gradient afterwards.
        dtype: FLUX compute dtype of the latent image ids. guidance: FLUX guidance embedding (None: no embedding).
    """

    def __init__(self, params: Sequence[torch.nn.Parameter], pool: ReplayPool, kind: str = "sd", *, vae,
                 encode_text: Callable, student_forward: Callable, teacher_forward: Callable, noise_scheduler,
                 batch_size: Optional[int] = None, micro_batch: Optional[int] = None,
                 uncond_frac: float = UNCOND_FRAC, beta: float = EMA_BETA, seed: int = 0, device=None,
                 resolution: int = 512, master_params: Optional[Sequence[torch.nn.Parameter]] = None,
                 dtype: torch.dtype = torch.bfloat16, guidance: Optional[float] = FLUX_GUIDANCE) -> None:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.params = list(params)
        if not self.params:
            raise ValueError("GRIP needs the trained parameters")
        self.master = None if master_params is None else list(master_params)
        if self.master is not None and [tuple(m.shape) for m in self.master] != [tuple(p.shape) for p in self.params]:
            raise ValueError("master_params must be the fp32 masters of params, in the same order")
        if not 0.0 <= float(uncond_frac) <= 1.0:
            raise ValueError(f"uncond_frac must be in [0, 1], got {uncond_frac!r}")
        self.pool, self.kind, self.vae, self.encode_text = pool, kind, vae, encode_text
        self.student_forward, self.teacher_forward = student_forward, teacher_forward
        self.batch_size = int(batch_size or DEFAULT_BATCH[kind])
        self.micro_batch = max(1, min(int(micro_batch or DEFAULT_MICRO_BATCH[kind]), self.batch_size))
        self.uncond_frac, self.resolution = float(uncond_frac), int(resolution)
        self.device = torch.device(device) if device is not None else self.params[0].device
        self.dtype, self.guidance = dtype, guidance
        self.balancer = NormBalancer(beta=beta)
        self.rng = np.random.default_rng(int(seed) + SEED_OFFSET)
        self.generator = make_generator(self.device, int(seed) + SEED_OFFSET)
        self.scheduler = noise_scheduler
        if kind == "flux":
            table = noise_scheduler
            if hasattr(type(table), "from_config") and hasattr(table, "config"):
                table = type(table).from_config(dict(table.config))   # untouched training tables
            self.times = table.timesteps.to(self.device)
            self.sigmas = table.sigmas.to(device=self.device, dtype=torch.float32)

    # ---------------------------------------------------------------------------------------- one batch
    def _drop_captions(self, texts: List[str]) -> Tuple[List[str], int]:
        if self.uncond_frac <= 0:
            return texts, 0
        mask = self.rng.random(len(texts)) < self.uncond_frac
        return ["" if drop else text for text, drop in zip(texts, mask)], int(mask.sum())

    def draw(self):
        """One replay batch ``(x_t, t, cond, n_uncond)`` from GRIP's own random streams."""
        images, texts = self.pool.sample(self.batch_size, self.rng, self.resolution)
        z = encode_latents(self.vae, pixels_from_images(images, self.device), self.kind)
        gen_device = self.generator.device
        noise = torch.randn(z.shape, generator=self.generator, device=gen_device, dtype=torch.float32).to(z.device)
        n = z.shape[0]
        if self.kind == "sd":
            t = torch.randint(0, int(self.scheduler.config.num_train_timesteps), (n,), generator=self.generator,
                              device=gen_device).to(z.device)
            x_t = self.scheduler.add_noise(z, noise, t)
            texts, n_uncond = self._drop_captions(texts)
            with torch.no_grad():
                cond = self.encode_text(texts).to(self.device)
            return x_t, t, cond, n_uncond
        index = torch.randint(0, int(len(self.times)), (n,), generator=self.generator, device=gen_device).to(z.device)
        texts, n_uncond = self._drop_captions(texts)
        with torch.no_grad():
            embeds, pooled, text_ids = self.encode_text(texts)
        sigma = self.sigmas[index].reshape(-1, 1, 1, 1)
        x_t = pack_latents((1 - sigma) * z + sigma * noise)
        _, _, h, w = z.shape
        guidance = None
        if self.guidance is not None:
            guidance = torch.full((n,), float(self.guidance), device=self.device, dtype=torch.float32)
        cond = FluxCond(embeds.to(self.device), pooled.to(self.device), text_ids.to(self.device),
                        latent_image_ids(h // 2, w // 2, self.device, self.dtype), guidance, (h, w))
        return x_t, self.times[index] / 1000, cond, n_uncond

    def replay_backward(self, after_backward: Optional[Callable[[], None]] = None) -> Dict[str, float]:
        """Back-propagate the batch-mean replay loss, ``micro_batch`` rows per pass (into the current ``.grad``)."""
        x_t, t, cond, n_uncond = self.draw()
        n, total = int(x_t.shape[0]), 0.0
        for start in range(0, n, self.micro_batch):
            rows = slice(start, min(start + self.micro_batch, n))
            with torch.no_grad():
                goal = self.teacher_forward(x_t[rows], t[rows], cond[rows]).detach()   # before the student graph
            prediction = self.student_forward(x_t[rows], t[rows], cond[rows])
            if self.kind == "flux":                # compare in the (B, C, h, w) layout of the latents
                goal, prediction = unpack_latents(goal, *cond.size), unpack_latents(prediction, *cond.size)
            chunk = F.mse_loss(prediction.float(), goal.float()) * ((rows.stop - rows.start) / n)
            chunk.backward()
            total += float(chunk.item())
        if after_backward is not None:
            after_backward()
        return {"rg_loss": total, "n_uncond": float(n_uncond)}

    # ------------------------------------------------------------------------------------------- update
    def step(self, after_replay_backward: Optional[Callable[[], None]] = None) -> Dict[str, float]:
        """GRIP on the current gradients: ``p.grad = g_u + lambda g_r`` (or ``master.grad``, fp32).

        ``after_replay_backward`` runs on the replay gradient before the norms (e.g. SalUn's saliency mask,
        applied to g_u by the method itself). Returns ``lambda``, the norms, the EMA and the replay loss.
        """
        if self.master is None:
            return self.balancer.apply(self.params, lambda: self.replay_backward(after_replay_backward))
        g_u: List[Optional[torch.Tensor]] = []
        for p in self.params:                  # g_u to the host in its own dtype; free the device copy
            g_u.append(None if p.grad is None else p.grad.detach().to("cpu"))
            p.grad = None
        extra = self.replay_backward(after_replay_backward)
        info = self.balancer.weight(global_norm(g_u), global_norm([p.grad for p in self.params]))
        lam, squared = info["lambda"], 0.0
        for p, master, gu in zip(self.params, self.master, g_u):
            combined = None if gu is None else gu.to(torch.float32)
            if p.grad is not None and lam != 0.0:
                scaled = p.grad.detach().to(device="cpu", dtype=torch.float32).mul_(lam)
                combined = scaled if combined is None else combined.add_(scaled)
            p.grad = None
            master.grad = combined
            if combined is not None:
                squared += float(torch.linalg.vector_norm(combined).item()) ** 2
        info.update(extra)
        info["grad_norm"] = squared ** 0.5
        return info


__all__ = [
    "SEED_OFFSET", "UNCOND_FRAC", "DEFAULT_BATCH", "DEFAULT_MICRO_BATCH", "FLUX_GUIDANCE", "ReplayPair",
    "ReplayPool", "prepare_image", "pixels_from_images", "encode_latents", "make_generator", "pack_latents",
    "unpack_latents", "latent_image_ids", "FluxCond", "flux_transformer_forward", "PromptCache", "MasterAdam",
    "GRIP",
]

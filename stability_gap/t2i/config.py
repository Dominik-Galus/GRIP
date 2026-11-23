"""Evaluation configuration (one JSON file per scenario and model family under ``configs/t2i/``).

Fields (paths are relative to ``data_dir``, which is relative to the working directory):

``scenario``, ``family`` (``"sd"`` / ``"flux"``), ``data_dir``, ``retain_prompts``, ``forget_prompts``,
``reference_dir`` (real retain images), ``reference_stats`` (their FID statistics, computed when missing),
``primary_reference`` (the retain bucket scored for FID), ``images_per_eval`` (retain images per bucket),
``forget_images_per_eval``, ``seed`` (base of the per-image seeds), ``sampler`` (generation settings),
``eval_precision``, ``fid_tau``, ``clip_model_id``, ``forget_recognizer``, ``device``, ``schedule`` and
``total_steps``. ``methods`` maps a base method to its own ``schedule`` / ``total_steps`` (the paper evaluates each
method on its own horizon); :meth:`EvalConfig.from_json` picks one with ``method=``.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Mapping, Optional, Union

from .generate import PRECISIONS
from .recognizers import RECOGNIZERS


@dataclass
class SamplerSettings:
    num_inference_steps: int = 25
    guidance_scale: float = 3.0
    height: int = 512
    width: int = 512
    scheduler: str = "dpmpp_2m"          # "default" keeps the pipeline's own scheduler (FLUX)
    batch_size: int = 32
    max_sequence_length: Optional[int] = None


@dataclass
class EvalConfig:
    output_dir: str
    scenario: str = ""
    family: str = "sd"
    model_id: str = ""
    data_dir: str = "."
    retain_prompts: str = "retain_prompts.json"
    forget_prompts: str = "forget_prompts.json"
    reference_dir: str = "reference"
    reference_stats: str = "fid_stats_512.npz"
    primary_reference: str = ""
    images_per_eval: Union[int, Dict[str, int]] = field(default_factory=dict)
    forget_images_per_eval: int = 0
    seed: int = 42
    sampler: SamplerSettings = field(default_factory=SamplerSettings)
    eval_precision: str = "bf16"
    fid_tau: float = 5.0
    clip_model_id: str = "openai/clip-vit-base-patch32"
    forget_recognizer: str = "clip"
    device: str = "cuda"
    schedule: str = "10"
    total_steps: Optional[int] = None
    method: Optional[str] = None
    methods: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.sampler, Mapping):
            self.sampler = SamplerSettings(**dict(self.sampler))
        if self.family not in ("sd", "flux"):
            raise ValueError(f"family must be 'sd' or 'flux', got {self.family!r}")
        if self.eval_precision not in PRECISIONS:
            raise ValueError(f"eval_precision must be one of {PRECISIONS}, got {self.eval_precision!r}")
        if self.forget_recognizer not in RECOGNIZERS:
            raise ValueError(f"forget_recognizer must be one of {RECOGNIZERS}, got {self.forget_recognizer!r}")
        if not self.primary_reference:
            raise ValueError("primary_reference (the retain bucket scored for FID) is required")

    # ------------------------------------------------------------------ paths
    def path(self, name: str) -> str:
        """``name`` resolved against ``data_dir`` (absolute paths are kept)."""
        return name if os.path.isabs(name) else os.path.join(self.data_dir, name)

    def budget(self, bucket: str) -> int:
        if isinstance(self.images_per_eval, int):
            return int(self.images_per_eval)
        if bucket not in self.images_per_eval:
            raise ValueError(f"images_per_eval has no entry for retain bucket {bucket!r}")
        return int(self.images_per_eval[bucket])

    def generate_kwargs(self) -> Dict[str, Any]:
        """Keyword arguments of :func:`stability_gap.t2i.diffusers_generate` for this config."""
        s = self.sampler
        return dict(height=s.height, width=s.width, num_inference_steps=s.num_inference_steps,
                    guidance_scale=s.guidance_scale, batch_size=s.batch_size, family=self.family,
                    scheduler=s.scheduler, max_sequence_length=s.max_sequence_length)

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalConfig":
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"unknown evaluation config fields: {unknown}")
        return cls(**dict(data))

    @classmethod
    def from_json(cls, path: str, output_dir: str, method: Optional[str] = None, **overrides: Any) -> "EvalConfig":
        """Load ``path``; ``method`` selects ``schedule`` / ``total_steps`` from ``methods``; ``overrides`` win."""
        with open(path) as handle:
            data = json.load(handle)
        data = {k: v for k, v in data.items() if not k.startswith("_")}   # "_comment" keys
        methods = dict(data.get("methods") or {})
        if method is None and len(methods) == 1:
            method = next(iter(methods))
        if method is not None:
            if method not in methods:
                raise ValueError(f"method {method!r} not in {path}; choose from {sorted(methods)}")
            data.update(methods[method])
            data["method"] = method
        elif methods and "total_steps" not in overrides:
            raise ValueError(f"{path} defines schedules for several methods {sorted(methods)}: pass method=...")
        data.update(overrides)
        data["output_dir"] = output_dir
        return cls.from_dict(data)


__all__ = ["EvalConfig", "SamplerSettings"]

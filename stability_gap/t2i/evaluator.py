"""In-loop text-to-image evaluator: retain FID, CLIP score and forget score along the unlearning trajectory.

Usage inside a training loop (``step`` = optimizer updates done)::

    evaluator = T2IEvaluator(EvalConfig.from_json("configs/t2i/imagenette_sd15.json", output_dir=run_dir,
                                                  method="esd_x"))
    generate = diffusers_generate(pipe, **evaluator.config.generate_kwargs())
    evaluator.maybe_eval(0, generate)               # before the first update
    for step in range(1, total_steps + 1):
        ...                                         # one optimizer update
        evaluator.maybe_eval(step, generate)
    evaluator.finalize(total_steps)

At every evaluation point of the schedule it generates the SAME retain and forget images (fixed prompts and
per-image seeds), computes

* ``fid_retain``: FID of the retain images of the primary reference bucket against the real reference statistics;
* ``clip_retain`` / ``clip_forget``: CLIP score (``100 * max(cos, 0)``) of each image with its own prompt;
* ``forget_score``: the scenario's recognizer score on the forget images (lower = more erased);

and appends one row to ``<output_dir>/trajectory.jsonl``. ``config.json`` holds the resolved configuration and
``summary.json`` (written by :meth:`T2IEvaluator.finalize`) the stability-gap metrics of
:mod:`stability_gap.metrics_t2i`. The Python, NumPy and torch random states are restored after every evaluation,
so evaluating never changes the training run's random draws.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from .clip_score import ClipMetric
from .config import EvalConfig
from .fid import InceptionExtractor, ensure_reference_statistics, fid_from_stats, moments
from .generate import GenerateFn, generation_precision
from .prompts import CONCEPTS_BUCKET, PromptSet, SampleRequest, bucket_counts
from .recognizers import build_recognizer, forget_score_key
from .schedule import EvalSchedule
from .seeds import SeedTable

SEED_STREAM = "eval"


@contextlib.contextmanager
def preserve_rng():
    """Restore the Python, NumPy and torch (CPU and CUDA) random states on exit."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a dependency of the package
        torch = None
    try:
        with torch.random.fork_rng() if torch is not None else contextlib.nullcontext():
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


class T2IEvaluator:
    """See the module docstring. ``extractor``, ``clip`` and ``recognizer`` are injectable (tests use fakes)."""

    def __init__(self, config: EvalConfig, *, extractor: Optional[Callable[[Sequence[Image.Image]], np.ndarray]] = None,
                 clip: Optional[ClipMetric] = None, recognizer=None, log: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.config = config
        self.log, self.clock = log, clock
        self.schedule = EvalSchedule.parse(config.schedule, config.total_steps)
        self.retain = PromptSet.load(config.path(config.retain_prompts), role="retain")
        self.forget = PromptSet.load(config.path(config.forget_prompts), role="forget")
        if len(self.retain) == 0:
            raise ValueError("no retain prompts")
        buckets = self.retain.buckets()
        if config.primary_reference not in buckets:
            raise ValueError(f"primary_reference {config.primary_reference!r} is not a retain bucket ({buckets})")
        seeds = SeedTable(config.seed)
        self.requests_retain: List[SampleRequest] = self.retain.allocate(
            {b: config.budget(b) for b in buckets}, seeds, SEED_STREAM)
        self.requests_forget: List[SampleRequest] = (
            self.forget.allocate({CONCEPTS_BUCKET: int(config.forget_images_per_eval)}, seeds, SEED_STREAM)
            if len(self.forget) and config.forget_images_per_eval > 0 else [])
        self._fid_index = [i for i, r in enumerate(self.requests_retain) if r.bucket == config.primary_reference]
        if len(self._fid_index) < 2:
            raise ValueError("FID needs at least two retain images in the primary reference bucket")
        self._extractor = extractor
        self._clip = clip
        self._recognizer = recognizer
        self._recognizer_ready = recognizer is not None
        self._clip_ready = False
        self._ref_stats = None
        self.rows: List[Dict[str, object]] = []
        self._evaluated: set = set()
        self.output_dir = config.output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.trajectory_path = os.path.join(self.output_dir, "trajectory.jsonl")
        if os.path.exists(self.trajectory_path):          # never mix two runs in one file
            idx = 0
            while os.path.exists(f"{self.trajectory_path}.{idx}.bak"):
                idx += 1
            os.replace(self.trajectory_path, f"{self.trajectory_path}.{idx}.bak")
        self._write_config()

    # ------------------------------------------------------------------ setup
    def _write_config(self) -> None:
        extra = {"schedule_spec": self.schedule.spec(),
                 "eval_steps": self.schedule.eval_steps() if self.schedule.total_steps is not None else None,
                 "retain_digest": self.retain.digest(), "forget_digest": self.forget.digest(),
                 "retain_concepts": self.retain.concepts(), "forget_concepts": self.forget.concepts(),
                 "n_images": {**bucket_counts(self.requests_retain), "forget": len(self.requests_forget)},
                 "package_versions": _package_versions()}
        with open(os.path.join(self.output_dir, "config.json"), "w") as handle:
            json.dump({**self.config.to_dict(), **extra}, handle, indent=2, default=str)

    @property
    def extractor(self):
        if self._extractor is None:
            self._extractor = InceptionExtractor(device=self.config.device)
        return self._extractor

    @property
    def clip(self) -> ClipMetric:
        if self._clip is None:
            self._clip = ClipMetric(self.config.clip_model_id, device=self.config.device)
        if not self._clip_ready:
            self._clip.prepare(self.retain, self.forget if len(self.forget) else None)
            self._clip_ready = True
        return self._clip

    @property
    def recognizer(self):
        if not self._recognizer_ready:
            self._recognizer = build_recognizer(self.config.forget_recognizer, device=self.config.device)
            self._recognizer_ready = True
        return self._recognizer

    def reference_stats(self):
        if self._ref_stats is None:
            c = self.config
            self._ref_stats = ensure_reference_statistics(c.path(c.reference_stats), c.path(c.reference_dir),
                                                          int(c.sampler.height), self._extractor, device=c.device)
        return self._ref_stats

    # ------------------------------------------------------------------ evaluate
    def should_eval(self, step: int) -> bool:
        return self.schedule.should_eval(step) and int(step) not in self._evaluated

    def maybe_eval(self, step: int, generate: GenerateFn) -> Optional[Dict[str, object]]:
        """Evaluate iff ``step`` is on the schedule and not evaluated yet; returns the trajectory row or ``None``."""
        if not self.should_eval(step):
            return None
        if not self.rows and int(step) != 0:
            raise RuntimeError(f"the first evaluation must be step 0 (the initial model), got step {step}")
        with preserve_rng():
            return self._evaluate(int(step), generate)

    def _generate(self, generate: GenerateFn, requests: Sequence[SampleRequest]) -> List[Image.Image]:
        if not requests:
            return []
        device_type = str(self.config.device).split(":")[0]
        with generation_precision(self.config.eval_precision, device_type):
            images = list(generate([r.prompt.text for r in requests], [int(r.seed) for r in requests]))
        if len(images) != len(requests):
            raise RuntimeError(f"generate returned {len(images)} images for {len(requests)} requests")
        return images

    def _evaluate(self, step: int, generate: GenerateFn) -> Dict[str, object]:
        started = self.clock()
        mu_ref, sigma_ref, _ = self.reference_stats()
        retain_images = self._generate(generate, self.requests_retain)
        forget_images = self._generate(generate, self.requests_forget)

        feats = np.asarray(self.extractor(retain_images))      # all retain images, then the primary bucket
        row: Dict[str, object] = {"step": step, "steps_covered": self.schedule.steps_covered(step)}
        row["fid_retain"] = fid_from_stats(*moments(feats[self._fid_index]), mu_ref, sigma_ref)
        scores: Dict[str, object] = {}
        scores.update(self.clip(retain_images, self.requests_retain, "retain"))
        if forget_images:
            scores.update(self.clip(forget_images, self.requests_forget, "forget"))
        if self.recognizer is not None:
            scores.update(self.recognizer(retain_images, self.requests_retain, "retain"))
            if forget_images:
                scores.update(self.recognizer(forget_images, self.requests_forget, "forget"))
        row["clip_retain"] = scores.pop("clip_retain")
        row["forget_score"] = scores.get(forget_score_key(self.config.forget_recognizer)) if forget_images else None
        row["forget_recognizer"] = self.config.forget_recognizer
        row.update(scores)
        row["n_images"] = {**bucket_counts(self.requests_retain), "forget": len(self.requests_forget)}
        row["wall_s"] = float(self.clock() - started)
        self.rows.append(row)
        self._evaluated.add(step)
        with open(self.trajectory_path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
        forget = row["forget_score"]
        self.log(f"[eval] step={step} fid_retain={row['fid_retain']:.2f} clip_retain={row['clip_retain']:.2f} "
                 f"forget_score={'n/a' if forget is None else format(forget, '.3f')} ({row['wall_s']:.0f}s)")
        return row

    # ------------------------------------------------------------------ output
    def finalize(self, last_step: Optional[int] = None) -> Dict[str, object]:
        """Write ``summary.json`` (stability-gap metrics of the trajectory so far) and return it."""
        from ..metrics_t2i import summarize

        summary: Dict[str, object] = {"num_evals": len(self.rows), "method": self.config.method,
                                      "scenario": self.config.scenario, "family": self.config.family}
        if self.rows:
            summary.update(summarize(self.rows, tau=self.config.fid_tau))
        if last_step is not None:
            last_eval = self.rows[-1]["step"] if self.rows else None
            summary["finalized_at_step"] = int(last_step)
            summary["complete"] = bool(last_eval == int(last_step)) and (
                self.config.total_steps is None or int(last_step) == int(self.config.total_steps))
        with open(os.path.join(self.output_dir, "summary.json"), "w") as handle:
            json.dump(summary, handle, indent=2, default=str)
        return summary


def _package_versions() -> Dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in ("torch", "torchvision", "diffusers", "transformers", "clean-fid", "numpy", "Pillow"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


__all__ = ["T2IEvaluator", "preserve_rng", "SEED_STREAM"]

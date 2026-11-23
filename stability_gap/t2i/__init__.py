"""In-loop evaluation of text-to-image unlearning (retain FID, CLIP score, forget recognizer score).

``EvalConfig.from_json(path, output_dir=..., method=...)`` loads a ``configs/t2i/*.json`` file,
``T2IEvaluator(config).maybe_eval(step, generate)`` evaluates at the schedule's steps and writes
``trajectory.jsonl``, ``diffusers_generate(pipe, ...)`` builds the ``generate(prompts, seeds)`` callable for a
diffusers pipeline. Data preparation: ``python -m stability_gap.t2i.prepare``.
"""
from __future__ import annotations

from .config import EvalConfig, SamplerSettings
from .evaluator import T2IEvaluator
from .generate import diffusers_generate
from .prompts import PromptItem, PromptSet, SampleRequest
from .schedule import EvalSchedule
from .seeds import SeedTable

__all__ = ["EvalConfig", "SamplerSettings", "T2IEvaluator", "diffusers_generate", "EvalSchedule", "SeedTable",
           "PromptItem", "PromptSet", "SampleRequest"]

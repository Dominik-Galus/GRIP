"""T2IEvaluator end to end on CPU with a fake generator, feature extractor, CLIP backend and recognizer."""
from __future__ import annotations

import glob
import json
import os
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from stability_gap.t2i import EvalConfig, T2IEvaluator  # noqa: E402
from stability_gap.t2i.clip_score import ClipMetric  # noqa: E402
from stability_gap.t2i.prompts import PromptItem, PromptSet  # noqa: E402

GRIP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def extractor(images):
    """Three features per image: mean of each channel."""
    return np.array([np.asarray(im, dtype=np.float64).reshape(-1, 3).mean(axis=0) for im in images])


class FakeClip:
    logit_scale = 100.0

    def text_embeds(self, texts):
        vecs = torch.tensor([[1.0, (sum(map(ord, t)) % 7) / 7.0] for t in texts])
        return vecs / vecs.norm(dim=-1, keepdim=True)

    def image_embeds(self, images):
        vecs = torch.tensor([[1.0, im.getpixel((0, 0))[1] / 255.0] for im in images])
        return vecs / vecs.norm(dim=-1, keepdim=True)


class FakeModel:
    """Images depend on (prompt, seed, weights); 'weights' drift and come back, like a stability gap."""

    def __init__(self):
        self.weight = 0.0
        self.calls = []

    def generate(self, prompts, seeds):
        self.calls.append((list(prompts), list(seeds)))
        out = []
        for prompt, seed in zip(prompts, seeds):
            rng = np.random.default_rng(seed % (2 ** 32))
            base = rng.integers(60, 180, size=3) + (sum(map(ord, prompt)) % 13)
            out.append(Image.new("RGB", (8, 8), tuple(int(v) for v in np.clip(base + self.weight, 0, 255))))
        return out


def recognizer(images, requests, role):
    if role != "forget":
        return {}
    return {"imagenet_forget_acc": float(np.mean([im.getpixel((0, 0))[0] > 150 for im in images]))}


@pytest.fixture()
def data_dir(tmp_path):
    data = tmp_path / "data"
    (data / "reference").mkdir(parents=True)
    retain = [PromptItem(f"an image of a c{i}", f"c{i}", "retain", "imagenette") for i in range(3)]
    PromptSet(retain).save(str(data / "retain_prompts.json"))
    PromptSet([PromptItem("an image of a church", "church", "forget")]).save(str(data / "forget_prompts.json"))
    rng = np.random.default_rng(0)
    for i in range(12):
        Image.new("RGB", (10, 8), tuple(int(v) for v in rng.integers(60, 190, size=3))).save(
            data / "reference" / f"{i:04d}.png")
    return data


def _config(data_dir, out, **overrides):
    values = dict(output_dir=str(out), scenario="imagenette", family="sd", data_dir=str(data_dir),
                  primary_reference="imagenette", images_per_eval={"imagenette": 12}, forget_images_per_eval=4,
                  reference_stats="fid_stats_8.npz", sampler={"height": 8, "width": 8}, device="cpu",
                  forget_recognizer="imagenet_resnet50", schedule="1x2,3", total_steps=8)
    values.update(overrides)
    return EvalConfig(**values)


def _evaluator(config):
    return T2IEvaluator(config, extractor=extractor, clip=ClipMetric(backend=FakeClip()), recognizer=recognizer,
                        log=lambda msg: None)


def test_trajectory_with_fixed_seeds(data_dir, tmp_path):
    out = tmp_path / "run"
    evaluator = _evaluator(_config(data_dir, out))
    model = FakeModel()
    evaluated = []
    for step in range(0, 9):
        if step:
            model.weight = {1: 20, 2: 60, 3: 90, 4: 70, 5: 40, 6: 10, 7: 5, 8: 0}[step]
        if evaluator.maybe_eval(step, model.generate) is not None:
            evaluated.append(step)
    assert evaluated == [0, 1, 2, 3, 6, 8]
    # every evaluation generates the same prompts with the same seeds: retain call, then forget call
    retain_calls, forget_calls = model.calls[0::2], model.calls[1::2]
    assert len(retain_calls) == len(forget_calls) == 6
    assert all(c == retain_calls[0] for c in retain_calls) and all(c == forget_calls[0] for c in forget_calls)
    assert len(retain_calls[0][0]) == 12 and len(forget_calls[0][0]) == 4
    assert len(set(retain_calls[0][1])) == 12

    rows = [json.loads(line) for line in open(out / "trajectory.jsonl")]
    assert [r["step"] for r in rows] == evaluated
    assert [r["steps_covered"] for r in rows] == [0, 1, 1, 1, 3, 2]
    for row in rows:
        for key in ("fid_retain", "clip_retain", "clip_forget", "forget_score", "wall_s", "n_images"):
            assert row[key] is not None
        assert row["forget_score"] == row["imagenet_forget_acc"]
        assert row["n_images"] == {"imagenette": 12, "forget": 4}
        assert set(row["clip_retain_per_concept"]) == {"c0", "c1", "c2"}
    fids = [r["fid_retain"] for r in rows]
    assert fids[3] > fids[0] and fids[-1] == pytest.approx(fids[0])    # gap at step 3, back at step 8

    config = json.load(open(out / "config.json"))
    assert config["eval_steps"] == [0, 1, 2, 3, 6, 8] and config["n_images"]["forget"] == 4
    summary = evaluator.finalize(8)
    assert summary["complete"] is True and summary["num_evals"] == 6
    assert summary["MT_FID"] == pytest.approx(max(fids) - fids[0])
    assert json.load(open(out / "summary.json"))["GGW"] == summary["GGW"]
    assert os.path.isfile(data_dir / "fid_stats_8.npz")


def test_first_evaluation_must_be_step_zero_and_steps_are_not_repeated(data_dir, tmp_path):
    evaluator = _evaluator(_config(data_dir, tmp_path / "run"))
    model = FakeModel()
    with pytest.raises(RuntimeError):
        evaluator.maybe_eval(1, model.generate)
    assert evaluator.maybe_eval(0, model.generate) is not None
    assert evaluator.maybe_eval(0, model.generate) is None
    assert evaluator.maybe_eval(4, model.generate) is None             # not on the schedule


def test_evaluation_does_not_change_training_random_draws(data_dir, tmp_path):
    def draws():
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    def noisy_generate(prompts, seeds):
        random.random(), np.random.rand(5), torch.rand(5)              # a generator that consumes global RNG
        return FakeModel().generate(prompts, seeds)

    for seed_everything in (random.seed, np.random.seed, torch.manual_seed):
        seed_everything(123)
    expected = draws()
    for seed_everything in (random.seed, np.random.seed, torch.manual_seed):
        seed_everything(123)
    _evaluator(_config(data_dir, tmp_path / "run")).maybe_eval(0, noisy_generate)
    assert draws() == expected


def test_old_trajectory_is_rotated(data_dir, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "trajectory.jsonl").write_text('{"step": 0}\n')
    _evaluator(_config(data_dir, out))
    assert not (out / "trajectory.jsonl").exists() and (out / "trajectory.jsonl.0.bak").exists()


def test_config_files_of_the_paper():
    expected = {
        ("imagenette", "sd"): ({"imagenette": 3000}, 300, "imagenet_resnet50", {"esd_x", "salun", "erasediff"}),
        ("coco", "sd"): ({"coco_car_free": 3000}, 300, "clip", {"esd_x", "salun", "erasediff"}),
        ("celebrity", "sd"): ({"coco_car_free": 3000, "concepts": 100}, 300, "gcd", {"esd_x", "salun", "erasediff"}),
        ("imagenette", "flux"): ({"imagenette": 1500}, 200, "imagenet_resnet50", {"esd_x", "unhype"}),
        ("coco", "flux"): ({"coco_car_free": 1500}, 200, "clip", {"esd_x", "unhype"}),
        ("celebrity", "flux"): ({"coco_car_free": 1500, "concepts": 100}, 200, "gcd", {"esd_x", "unhype"}),
    }
    paths = sorted(glob.glob(os.path.join(GRIP_ROOT, "configs", "t2i", "*.json")))
    assert len(paths) == 6
    for path in paths:
        raw = json.load(open(path))
        budget, n_forget, recognizer_name, methods = expected[(raw["scenario"], raw["family"])]
        assert set(raw["methods"]) == methods
        with pytest.raises(ValueError):
            EvalConfig.from_json(path, output_dir="x")                  # several methods: method= is required
        for method in methods:
            cfg = EvalConfig.from_json(path, output_dir="x", method=method)
            assert cfg.images_per_eval == budget and cfg.forget_images_per_eval == n_forget
            assert cfg.forget_recognizer == recognizer_name and cfg.eval_precision == "bf16"
            assert cfg.fid_tau == 5.0 and cfg.seed == 42 and cfg.sampler.height == cfg.sampler.width == 512
            assert cfg.total_steps == raw["methods"][method]["total_steps"]
            s = cfg.sampler
            if cfg.family == "sd":
                assert (s.num_inference_steps, s.guidance_scale, s.scheduler) == (25, 3.0, "dpmpp_2m")
            else:
                assert (s.num_inference_steps, s.guidance_scale, s.scheduler, s.max_sequence_length) == \
                    (28, 3.5, "default", 512)
            kwargs = cfg.generate_kwargs()
            assert kwargs["family"] == cfg.family and kwargs["num_inference_steps"] == s.num_inference_steps
    cfg = EvalConfig.from_json(paths[0], output_dir="x", method="esd_x", schedule="5", device="cpu")
    assert cfg.schedule == "5" and cfg.device == "cpu"

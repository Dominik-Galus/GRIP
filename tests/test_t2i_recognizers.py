"""CLIP score / CLIP recognizer, ImageNet recognizer and the GCD rule, with fake backends."""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from stability_gap.t2i.clip_score import ClipMetric  # noqa: E402
from stability_gap.t2i.prompts import PromptItem, PromptSet, SampleRequest  # noqa: E402
from stability_gap.t2i.recognizers import GcdRecognizer, ImageNetRecognizer, build_recognizer, forget_score_key  # noqa: E402


class FakeClip:
    """Text and image embeddings in 2-D: text vectors fixed per text, image vector from the red channel."""

    logit_scale = 10.0

    def __init__(self, text_vectors):
        self.text_vectors = text_vectors

    def text_embeds(self, texts):
        vecs = torch.tensor([self.text_vectors[t] for t in texts], dtype=torch.float32)
        return vecs / vecs.norm(dim=-1, keepdim=True)

    def image_embeds(self, images):
        angles = [im.getpixel((0, 0))[0] / 255.0 * math.pi / 2 for im in images]
        return torch.tensor([[math.cos(a), math.sin(a)] for a in angles], dtype=torch.float32)


def _req(item, idx=0):
    return SampleRequest(prompt=item, prompt_idx=idx, image_idx=0, seed=0)


def _img(red):
    return Image.new("RGB", (4, 4), (red, 0, 0))


def test_clip_score_and_forget_probability():
    retain = PromptSet([PromptItem("a street", "coco_car_free", "retain", "coco_car_free"),
                        PromptItem("a kitchen", "coco_car_free", "retain", "coco_car_free")])
    forget = PromptSet([PromptItem("a photo of a car", "car", "forget")])
    vectors = {"a street": [1.0, 0.0], "a kitchen": [1.0, 0.0], "a photo of a car": [0.0, 1.0]}
    metric = ClipMetric(backend=FakeClip(vectors))
    metric.prepare(retain, forget)
    assert metric.class_names == ["coco_car_free", "car"]
    # retain image along the x axis: cos 1 with its prompt -> score 100; second image at 90 degrees -> 0
    out = metric([_img(0), _img(255)], [_req(retain[0], 0), _req(retain[1], 1)], "retain")
    assert out["clip_retain"] == pytest.approx(50.0, abs=1e-4)
    assert out["clip_retain_per_concept"] == {"coco_car_free": pytest.approx(50.0, abs=1e-4)}
    assert out["clip_retain_concept_acc"] is None                       # one retain concept
    # forget image along y: logits 10 * (0, 1) -> softmax mass on car = e^10 / (1 + e^10)
    out = metric([_img(255)], [_req(forget[0])], "forget")
    assert out["clip_forget"] == pytest.approx(100.0, abs=1e-3)
    assert out["clip_forget_prob"] == pytest.approx(math.exp(10) / (1 + math.exp(10)), rel=1e-5)


def test_clip_prototype_is_mean_of_prompt_embeddings_and_concept_accuracy():
    retain = PromptSet([PromptItem("a1", "A", "retain", None), PromptItem("a2", "A", "retain", None),
                        PromptItem("b1", "B", "retain", None)])
    vectors = {"a1": [1.0, 0.2], "a2": [1.0, -0.2], "b1": [0.0, 1.0]}
    metric = ClipMetric(backend=FakeClip(vectors))
    metric.prepare(retain, None)
    proto_a = metric._prototypes[0]
    assert proto_a[0].item() == pytest.approx(1.0, abs=1e-6) and proto_a[1].item() == pytest.approx(0.0, abs=1e-6)
    out = metric([_img(0), _img(255)], [_req(retain[0], 0), _req(retain[2], 2)], "retain")
    assert out["clip_retain_concept_acc"] == 1.0
    out = metric([_img(255)], [_req(retain[0], 0)], "retain")
    assert out["clip_retain_concept_acc"] == 0.0
    # image (0, 1) against prompt a1 (1, 0.2) normalised
    assert out["clip_retain"] == pytest.approx(100 * max(0.0, 0.2 / math.hypot(1.0, 0.2)), abs=1e-4)


def test_imagenet_recognizer_scores_church_and_retain_classes():
    church = PromptItem("an image of a church", "church", "forget")
    tench = PromptItem("an image of a tench", "tench", "retain", "imagenette")
    golf = PromptItem("an image of a golf ball", "golf ball", "retain", "imagenette")
    preds = iter([[497, 0, 498, 497], [0, 1, 574]])
    rec = ImageNetRecognizer(classifier=lambda images: next(preds))
    out = rec([_img(0)] * 4, [_req(church)] * 4, "forget")
    assert out == {"imagenet_forget_acc": 0.5}
    out = rec([_img(0)] * 3, [_req(tench), _req(tench), _req(golf)], "retain")
    assert out["imagenet_retain_acc"] == pytest.approx(2 / 3)
    assert out["imagenet_retain_acc_by_class"] == {"tench": 0.5, "golf ball": 1.0}
    assert forget_score_key("imagenet_resnet50") == "imagenet_forget_acc"
    assert forget_score_key("clip") == "clip_forget_prob"
    assert build_recognizer("clip") is None
    with pytest.raises(ValueError):
        build_recognizer("nope")


def test_gcd_rule_top1_given_face():
    names = [PromptItem("A portrait of Adam Driver", "Adam Driver", "forget"),
             PromptItem("A sketch of Anna Kendrick", "Anna Kendrick", "forget")]
    outputs = iter([
        [[[("Adam_Driver_[m.0abc]", 0.9), ("Someone_Else_[m.1]", 0.05)]]],   # correct top-1
        [],                                                                 # no face detected
        [[[("Someone_Else_[m.1]", 0.6), ("Anna_Kendrick_[m.2]", 0.3)]]],    # wrong top-1
        [[[("anna_kendrick", 0.7)]]],                                       # correct, case-insensitive
    ])
    rec = GcdRecognizer(predictor=lambda array: next(outputs))
    reqs = [_req(names[0]), _req(names[0]), _req(names[1]), _req(names[1])]
    out = rec([_img(0)] * 4, reqs, "forget")
    assert out["gcd_forget_acc"] == pytest.approx(2 / 3)
    assert out["gcd_no_face_frac"] == pytest.approx(0.25)
    assert rec([_img(0)], reqs[:1], "retain") == {}

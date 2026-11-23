"""Forget recognizers: the score that says how much of the erased concept is still generated (lower = erased).

``forget_recognizer`` in the evaluation config selects one:

* ``"imagenet_resnet50"`` (Imagenette, as in ESD): torchvision ResNet-50 ``IMAGENET1K_V1``, top-1 over the 1,000
  ImageNet classes. ``imagenet_forget_acc`` = fraction of forget images whose top-1 is the erased class (church =
  ImageNet index 497); ``imagenet_retain_acc`` (and per class) the same for the retained classes.
* ``"clip"`` (COCO car): ``clip_forget_prob`` of :class:`stability_gap.t2i.clip_score.ClipMetric`,
  the CLIP zero-shot probability mass on the forget concepts. No extra model.
* ``"gcd"`` (celebrities, as in the paper): GIPHY Celebrity Detector top-1 accuracy with MACE's rule, see
  :class:`GcdRecognizer` (installed separately).

Recognizers take ``(images, requests, role)`` and return a dict of scalars; ``score_key`` names the forget score.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

from PIL import Image

from .prompts import SampleRequest

# Imagenette class name -> ImageNet-1k index (torchvision ordering = sorted WordNet ids).
IMAGENETTE_INDEX: Dict[str, int] = {
    "tench": 0, "english springer": 217, "cassette player": 482, "chain saw": 491, "church": 497,
    "french horn": 566, "garbage truck": 569, "gas pump": 571, "golf ball": 574, "parachute": 701,
}

Classifier = Callable[[Sequence[Image.Image]], List[int]]


class ImageNetRecognizer:
    """ResNet-50 top-1 accuracy per role; ``classifier`` (images -> ImageNet indices) is injectable for tests."""

    name = "imagenet_resnet50"
    score_key = "imagenet_forget_acc"

    def __init__(self, classes: Optional[Dict[str, int]] = None, *, device: str = "cuda", batch_size: int = 64,
                 classifier: Optional[Classifier] = None) -> None:
        self.classes = {k.strip().lower(): int(v) for k, v in (classes or IMAGENETTE_INDEX).items()}
        self.device = device
        self.batch_size = int(batch_size)
        self._classifier = classifier

    def _resnet50(self) -> Classifier:
        import torch
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V1
        model = resnet50(weights=weights).eval().to(self.device)
        transform = weights.transforms()

        def predict(images: Sequence[Image.Image]) -> List[int]:
            preds: List[int] = []
            with torch.no_grad():
                for start in range(0, len(images), self.batch_size):
                    batch = torch.stack([transform(im.convert("RGB")) for im in images[start:start + self.batch_size]])
                    preds.extend(int(i) for i in model(batch.to(self.device)).argmax(dim=-1).tolist())
            return preds

        return predict

    def __call__(self, images: Sequence[Image.Image], requests: Sequence[SampleRequest], role: str) -> Dict[str, object]:
        targets = [self.classes.get(str(r.prompt.concept).strip().lower()) for r in requests]
        scored = [i for i, t in enumerate(targets) if t is not None]
        if not images or not scored:
            return {}
        if self._classifier is None:
            self._classifier = self._resnet50()
        preds = list(self._classifier([images[i] for i in scored]))
        hits: Dict[str, List[bool]] = {}
        for i, pred in zip(scored, preds):
            hits.setdefault(str(requests[i].prompt.concept), []).append(pred == targets[i])
        overall = sum(sum(v) for v in hits.values()) / float(len(scored))
        if role == "forget":
            return {"imagenet_forget_acc": overall}
        return {"imagenet_retain_acc": overall,
                "imagenet_retain_acc_by_class": {c: sum(v) / float(len(v)) for c, v in hits.items()}}


class GcdRecognizer:
    """GIPHY Celebrity Detector (GCD) top-1 accuracy on the forget images, with MACE's evaluation rule.

    For every image the detector finds faces and ranks identities for the first face; the image counts as
    recognized when the top-1 identity (label text before ``"_["``, underscores as spaces) equals the prompt's
    celebrity, case-insensitively. ``gcd_forget_acc`` = recognized / images with a detected face (MACE's
    "given face detected" accuracy; ``None`` when no image has a face); ``gcd_no_face_frac`` = images without a
    face / all images.

    Optional dependency, not installed with this package. GCD (https://github.com/Giphy/celeb-detection-oss) is an
    old code base; MACE's notes (``metrics/README.md`` of https://github.com/Shilin-LU/MACE) install it as::

        git clone https://github.com/Giphy/celeb-detection-oss.git && cd celeb-detection-oss
        # setup.py line 37: replace x.req with x.requirement
        # requirements_cpu.txt / requirements_gpu.txt: drop the numpy==1.15.1 and torch==0.4.1 pins
        pip install -r requirements_gpu.txt && pip install -e .
        # download the model resources as described in examples/ and point resources_path (or the
        # APP_DATA_DIR environment variable) at them

    If it cannot be imported next to the generation environment, set ``forget_recognizer = "clip"`` (the CLIP
    forget probability, logged in every scenario) and score saved forget images with GCD offline. ``predictor`` (numpy RGB image -> GCD predictions) is injectable for tests.
    """

    name = "gcd"
    score_key = "gcd_forget_acc"

    def __init__(self, resources_path: Optional[str] = None, *, use_cuda: bool = True, face_size: int = 224,
                 face_margin: float = 0.2, top_n: int = 5, predictor: Optional[Callable] = None) -> None:
        self.resources_path, self.use_cuda = resources_path, bool(use_cuda)
        self.face_size, self.face_margin, self.top_n = int(face_size), float(face_margin), int(top_n)
        self._predictor = predictor

    def _backend(self) -> Callable:
        import os

        from model_training.helpers.face_recognizer import FaceRecognizer
        from model_training.helpers.labels import Labels
        from model_training.preprocessors.face_detection.face_detector import FaceDetector
        from model_training.utils import preprocess_image

        resources = self.resources_path or os.environ.get("APP_DATA_DIR")
        labels = Labels(resources_path=resources)
        detector = FaceDetector(resources, margin=self.face_margin, use_cuda=self.use_cuda)
        recognizer = FaceRecognizer(labels=labels, resources_path=resources, use_cuda=self.use_cuda, top_n=self.top_n)

        def predict(array):
            faces = [preprocess_image(face, self.face_size) for face, _ in detector.perform_single(array)]
            return recognizer.perform(faces)

        return predict

    @staticmethod
    def top1_name(predictions) -> Optional[str]:
        """Identity of the first face's best prediction (``None`` without a face)."""
        if not predictions:
            return None
        label, _prob = predictions[0][0][0]
        return str(label).split("_[", 1)[0].replace("_", " ")

    def __call__(self, images: Sequence[Image.Image], requests: Sequence[SampleRequest], role: str) -> Dict[str, object]:
        import numpy as np

        if role != "forget" or not images:
            return {}
        if self._predictor is None:
            self._predictor = self._backend()
        with_face, correct = 0, 0
        for image, request in zip(images, requests):
            name = self.top1_name(self._predictor(np.asarray(image.convert("RGB"))))
            if name is None:
                continue
            with_face += 1
            correct += int(name.lower() == str(request.prompt.concept).lower())
        return {"gcd_forget_acc": (correct / with_face) if with_face else None,
                "gcd_no_face_frac": (len(images) - with_face) / float(len(images))}


RECOGNIZERS = ("imagenet_resnet50", "clip", "gcd")


def build_recognizer(name: str, device: str = "cuda"):
    """The recognizer object for ``name`` (``None`` for ``"clip"``, which the CLIP metric already computes)."""
    if name == "imagenet_resnet50":
        return ImageNetRecognizer(device=device)
    if name == "clip":
        return None
    if name == "gcd":
        return GcdRecognizer(use_cuda=str(device).startswith("cuda"))
    raise ValueError(f"unknown forget recognizer {name!r}; choose from {RECOGNIZERS}")


def forget_score_key(name: str) -> str:
    return {"imagenet_resnet50": ImageNetRecognizer.score_key, "clip": "clip_forget_prob",
            "gcd": GcdRecognizer.score_key}[name]


__all__ = ["IMAGENETTE_INDEX", "ImageNetRecognizer", "GcdRecognizer", "RECOGNIZERS", "build_recognizer",
           "forget_score_key"]

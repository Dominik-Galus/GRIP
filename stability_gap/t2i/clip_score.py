"""CLIP score of generated images and the CLIP zero-shot recognizer (OpenAI CLIP ViT-B/32 by default).

Per role (``retain`` / ``forget``):

* ``clip_<role>``: mean over images of ``100 * max(cos(image, own prompt), 0)``, the paper's CLIP score
  (``CLIP_r`` for retain images); ``clip_<role>_per_concept`` the same per concept.
* Concept prototypes: one text prototype per concept, the normalized mean of the normalized embeddings of all
  prompts of that concept (retain concepts first, then forget concepts not among them). Logits are the CLIP
  logit scale times the cosine to each prototype.
* ``clip_forget_prob`` (forget images): mean softmax probability mass on the forget concepts. This is the
  recognizer score on COCO (2 prototypes: car from the 8 forget prompts, car-free from the 2,000 retain captions)
  and on celebrities with ``forget_recognizer = "clip"`` (201 prototypes: car-free COCO captions, 100 retained
  and 100 erased identities).
* ``clip_retain_concept_acc`` (retain images): top-1 accuracy over the prototypes (``None`` with one retain
  concept).

The default backend runs ``transformers``' CLIP in fp32 with autocast disabled, batches of 64.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from PIL import Image

from .prompts import PromptSet, SampleRequest


class HFClipBackend:
    """``transformers`` CLIP: normalized text and image embeddings (cached per text) and the logit scale."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cuda", batch_size: int = 64):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(model_id).eval().to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.batch_size = int(batch_size)
        self._text_cache: Dict[str, object] = {}

    @property
    def logit_scale(self) -> float:
        return float(self.model.logit_scale.exp().item()) if hasattr(self.model, "logit_scale") else 100.0

    def text_embeds(self, texts: Sequence[str]):
        torch = self.torch
        missing = [t for t in dict.fromkeys(texts) if t not in self._text_cache]
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
            for start in range(0, len(missing), self.batch_size):
                chunk = missing[start:start + self.batch_size]
                inputs = self.processor(text=chunk, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self.model.get_text_features(**inputs)
                embeds = getattr(out, "text_embeds", out)
                embeds = embeds / embeds.norm(dim=-1, keepdim=True)
                for text, vec in zip(chunk, embeds):
                    self._text_cache[text] = vec.detach()
        return torch.stack([self._text_cache[t] for t in texts])

    def image_embeds(self, images: Sequence[Image.Image]):
        torch = self.torch
        chunks = []
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
            for start in range(0, len(images), self.batch_size):
                inputs = self.processor(images=list(images[start:start + self.batch_size]), return_tensors="pt")
                out = self.model.get_image_features(pixel_values=inputs["pixel_values"].to(self.device))
                embeds = getattr(out, "image_embeds", out)
                chunks.append(embeds / embeds.norm(dim=-1, keepdim=True))
        return torch.cat(chunks, dim=0)


class ClipMetric:
    """CLIP score and concept prototypes; ``backend`` is injectable (tests use a fake)."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cuda", backend=None) -> None:
        self.model_id, self.device = model_id, device
        self._backend = backend
        self.class_names: List[str] = []
        self.n_retain_classes = 0
        self._prototypes = None

    @property
    def backend(self):
        if self._backend is None:
            self._backend = HFClipBackend(self.model_id, self.device)
        return self._backend

    def prepare(self, retain: PromptSet, forget: Optional[PromptSet]) -> None:
        import torch

        retain_concepts = retain.concepts()
        forget_concepts = [c for c in (forget.concepts() if forget else []) if c not in retain_concepts]
        self.class_names = retain_concepts + forget_concepts
        self.n_retain_classes = len(retain_concepts)
        texts_by_concept: Dict[str, List[str]] = {c: [] for c in self.class_names}
        for item in list(retain) + (list(forget) if forget else []):
            texts_by_concept.setdefault(item.concept, []).append(item.text)
        protos = []
        for concept in self.class_names:
            proto = self.backend.text_embeds(texts_by_concept[concept]).mean(dim=0)
            protos.append(proto / proto.norm())
        self._prototypes = torch.stack(protos) if protos else None

    def __call__(self, images: Sequence[Image.Image], requests: Sequence[SampleRequest], role: str) -> Dict[str, object]:
        import torch

        if not images:
            return {}
        if len(images) != len(requests):
            raise ValueError("image and request counts differ")
        img = self.backend.image_embeds(images)
        txt = self.backend.text_embeds([r.prompt.text for r in requests])
        cos = (img * txt).sum(dim=-1)
        out: Dict[str, object] = {f"clip_{role}": float((100.0 * cos.clamp(min=0)).mean().item())}
        per_concept = {}
        for concept in dict.fromkeys(r.prompt.concept for r in requests):
            idx = [i for i, r in enumerate(requests) if r.prompt.concept == concept]
            per_concept[concept] = float((100 * cos[idx].clamp(min=0)).mean().item())
        out[f"clip_{role}_per_concept"] = per_concept
        if self._prototypes is None:
            return out
        logits = self.backend.logit_scale * (img @ self._prototypes.T)
        if role == "retain":
            if self.n_retain_classes >= 2:
                true_idx = torch.tensor([self.class_names.index(r.prompt.concept) for r in requests],
                                        device=logits.device)
                out["clip_retain_concept_acc"] = float((logits.argmax(dim=-1) == true_idx).float().mean().item())
            else:
                out["clip_retain_concept_acc"] = None
        elif role == "forget":
            if len(self.class_names) > self.n_retain_classes:
                probs = logits.softmax(dim=-1)
                out["clip_forget_prob"] = float(probs[:, self.n_retain_classes:].sum(dim=-1).mean().item())
            else:
                out["clip_forget_prob"] = None
        return out


__all__ = ["ClipMetric", "HFClipBackend"]

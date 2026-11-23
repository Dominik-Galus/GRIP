"""Prompt sets with concept labels, roles and FID reference groups, and the per-image allocation.

File format (written by ``python -m stability_gap.t2i.prepare``)::

    {"version": 1, "items": [{"text": ..., "concept": ..., "role": "retain"|"forget", "reference": name|null}]}

An item's ``reference`` names the real-image reference its generations are scored against for FID
(``"imagenette"``, ``"coco_car_free"``); items without one form the ``"concepts"`` bucket, which only feeds the CLIP
score (the retained celebrities). :meth:`PromptSet.allocate` turns a per-bucket image budget into a deterministic
list of :class:`SampleRequest`: inside a bucket the images go round robin over the concepts, then over the prompts
of each concept (in file order), and every image gets its own seed from :class:`SeedTable`.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Union

from .seeds import SeedTable

CONCEPTS_BUCKET = "concepts"
ROLES = ("retain", "forget")


@dataclass(frozen=True)
class PromptItem:
    text: str
    concept: str
    role: str = "retain"
    reference: Optional[str] = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {self.role!r}")
        if not self.text:
            raise ValueError("prompt text must be non-empty")

    @property
    def bucket(self) -> str:
        return self.reference if self.reference else CONCEPTS_BUCKET

    def to_dict(self) -> Dict[str, object]:
        return {"text": self.text, "concept": self.concept, "role": self.role, "reference": self.reference}


@dataclass(frozen=True)
class SampleRequest:
    prompt: PromptItem
    prompt_idx: int
    image_idx: int
    seed: int

    @property
    def bucket(self) -> str:
        return self.prompt.bucket


class PromptSet(Sequence[PromptItem]):
    def __init__(self, items: Iterable[PromptItem]) -> None:
        self._items: List[PromptItem] = list(items)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return PromptSet(self._items[index])
        return self._items[index]

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[PromptItem]:
        return iter(self._items)

    @classmethod
    def load(cls, path: str, *, role: Optional[str] = None) -> "PromptSet":
        """Load a prompt-set JSON file; ``role`` keeps only the items with that role."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"prompt set not found: {path}")
        with open(path) as handle:
            payload = json.load(handle)
        items = [PromptItem(text=str(entry["text"]), concept=str(entry.get("concept") or entry["text"]),
                            role=str(entry.get("role") or "retain"), reference=entry.get("reference"))
                 for entry in payload.get("items", [])]
        if role is not None:
            items = [item for item in items if item.role == role]
        return cls(items)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as handle:
            json.dump({"version": 1, "items": [item.to_dict() for item in self._items]}, handle, indent=1,
                      ensure_ascii=False)

    def texts(self) -> List[str]:
        return [item.text for item in self._items]

    def concepts(self) -> List[str]:
        """Ordered unique concept labels."""
        return list(OrderedDict((item.concept, None) for item in self._items))

    def buckets(self) -> List[str]:
        return list(OrderedDict((item.bucket, None) for item in self._items))

    def digest(self) -> str:
        """SHA-256 prefix of the canonical JSON of the items (stable across processes and platforms)."""
        canonical = json.dumps([item.to_dict() for item in self._items], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def allocate(self, budget: Union[int, Mapping[str, int]], seed_table: SeedTable,
                 stream: str = "eval") -> List[SampleRequest]:
        """Deterministic image requests for a per-bucket budget.

        ``budget`` is one integer for every bucket or a mapping ``bucket -> n`` (missing buckets get no images).
        Requests come back sorted by ``(prompt_idx, image_idx)``.
        """
        by_bucket: Dict[str, List[int]] = OrderedDict()
        for idx, item in enumerate(self._items):
            by_bucket.setdefault(item.bucket, []).append(idx)
        counters: Dict[int, int] = {}
        requests: List[SampleRequest] = []
        for bucket, indices in by_bucket.items():
            n = int(budget) if isinstance(budget, int) else int(budget.get(bucket, 0))
            if n <= 0:
                continue
            per_concept: Dict[str, List[int]] = OrderedDict()
            for idx in indices:
                per_concept.setdefault(self._items[idx].concept, []).append(idx)
            concepts = list(per_concept)
            for k in range(n):
                concept = concepts[k % len(concepts)]
                prompts = per_concept[concept]
                prompt_idx = prompts[(k // len(concepts)) % len(prompts)]
                image_idx = counters.get(prompt_idx, 0)
                counters[prompt_idx] = image_idx + 1
                requests.append(SampleRequest(prompt=self._items[prompt_idx], prompt_idx=prompt_idx,
                                              image_idx=image_idx, seed=seed_table.seed(stream, prompt_idx, image_idx)))
        requests.sort(key=lambda r: (r.prompt_idx, r.image_idx))
        return requests


def bucket_counts(requests: Sequence[SampleRequest]) -> Dict[str, int]:
    counts: Dict[str, int] = OrderedDict()
    for request in requests:
        counts[request.bucket] = counts.get(request.bucket, 0) + 1
    return counts


__all__ = ["CONCEPTS_BUCKET", "PromptItem", "PromptSet", "SampleRequest", "bucket_counts"]

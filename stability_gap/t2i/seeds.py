"""Deterministic, platform-stable generation seeds.

Every generated image is identified by ``(stream, prompt_idx, image_idx)``; its seed is a BLAKE2b hash of
``"<base_seed>|<stream>|<prompt_idx>|<image_idx>"``, so it does not depend on Python's hash randomisation, on the
platform or on how images are batched. The evaluator uses the stream ``"eval"`` at every evaluation step, so the
same prompts are generated from the same initial noise along the whole trajectory.
"""
from __future__ import annotations

import hashlib

_MASK63 = (1 << 63) - 1


class SeedTable:
    def __init__(self, base_seed: int) -> None:
        self.base_seed = int(base_seed)

    def seed(self, stream: str, prompt_idx: int, image_idx: int) -> int:
        """A 63-bit seed for image ``image_idx`` of prompt ``prompt_idx`` in ``stream``."""
        key = f"{self.base_seed}|{stream}|{int(prompt_idx)}|{int(image_idx)}".encode("utf-8")
        digest = hashlib.blake2b(key, digest_size=8).digest()
        return int.from_bytes(digest, "big") & _MASK63


__all__ = ["SeedTable"]

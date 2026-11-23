"""FID: clean-fid Inception-v3 features, Gaussian statistics, and the Frechet distance.

* :class:`InceptionExtractor`: clean-fid's Inception-v3 (2048-d pool features) with the "clean" anti-aliased
  resize, run in fp32 with autocast disabled. Generated images go in at the evaluation resolution (512 px).
* Real reference images are center-cropped to a square and resized (bicubic) to the evaluation resolution
  before feature extraction (:func:`prepare_real_image`), so scans and generations share preprocessing.
* :func:`reference_statistics` turns a reference folder into ``(mu, sigma)`` once; the evaluator stores them in
  ``fid_stats_<size>.npz`` and compares every evaluation against them.
* :func:`fid_from_stats` is pure numpy (symmetric eigendecompositions instead of ``scipy.linalg.sqrtm``,
  numerically equivalent to clean-fid's ``frechet_distance``).
"""
from __future__ import annotations

import os
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")

FeatureExtractor = Callable[[Sequence[Image.Image]], np.ndarray]


def _sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    sym = (matrix + matrix.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, 0.0, None)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def moments(feats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and covariance (``np.cov``, unbiased) of an ``(N, D)`` feature matrix, in float64."""
    feats = np.asarray(feats, dtype=np.float64)
    if feats.ndim != 2:
        raise ValueError(f"features must be (N, D), got shape {feats.shape}")
    if feats.shape[0] == 0 or feats.shape[1] == 0 or not np.isfinite(feats).all():
        raise ValueError("FID requires nonempty, finite features")
    mu = feats.mean(axis=0)
    if feats.shape[0] < 2:
        sigma = np.zeros((feats.shape[1], feats.shape[1]))
    else:
        sigma = np.atleast_2d(np.cov(feats, rowvar=False))
    return mu, sigma


def fid_from_stats(mu1: np.ndarray, s1: np.ndarray, mu2: np.ndarray, s2: np.ndarray) -> float:
    """Frechet distance ``||mu1 - mu2||^2 + tr(s1) + tr(s2) - 2 tr((s1^1/2 s2 s1^1/2)^1/2)``."""
    mu1, mu2 = np.asarray(mu1, dtype=np.float64), np.asarray(mu2, dtype=np.float64)
    s1, s2 = np.asarray(s1, dtype=np.float64), np.asarray(s2, dtype=np.float64)
    if mu1.shape != mu2.shape:
        raise ValueError(f"feature dims differ: {mu1.shape} vs {mu2.shape}")
    diff = mu1 - mu2
    root1 = _sqrtm_psd(s1)
    inner = root1 @ s2 @ root1
    eig = np.clip(np.linalg.eigvalsh((inner + inner.T) / 2.0), 0.0, None)
    tr_covmean = float(np.sqrt(eig).sum())
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean)


def fid_from_features(a: np.ndarray, b: np.ndarray) -> float:
    """FID between two feature matrices (``fid(a, a) == 0``; a pure mean shift ``d`` gives ``||d||^2``)."""
    return fid_from_stats(*moments(a), *moments(b))


def list_images(folder: str) -> List[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))


def prepare_real_image(image: Image.Image, size: int) -> Image.Image:
    """Center-crop to a square and resize (bicubic) to ``size``, the evaluation resolution."""
    image = image.convert("RGB")
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    image = image.crop((left, top, left + side, top + side))
    if side != size:
        image = image.resize((size, size), Image.BICUBIC)
    return image


class InceptionExtractor:
    """clean-fid Inception-v3 features (2048-d) with the "clean" resize; needs ``torch`` and ``clean-fid``."""

    name = "clean-inception"

    def __init__(self, device: str = "cuda", mode: str = "clean", batch_size: int = 64) -> None:
        import torch
        from cleanfid import fid as cleanfid
        from cleanfid.resize import build_resizer

        self._torch = torch
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.model = cleanfid.build_feature_extractor(mode, self.device)
        self._resize = build_resizer(mode)

    def _prepare(self, image: Image.Image) -> np.ndarray:
        resized = self._resize(np.asarray(image.convert("RGB")))  # float32 HxWx3 in [0, 255] ("clean" mode)
        if resized.dtype == np.uint8:
            resized = resized.astype(np.float32)
        return resized

    def __call__(self, images: Sequence[Image.Image]) -> np.ndarray:
        torch = self._torch
        feats: List[np.ndarray] = []
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
            for start in range(0, len(images), self.batch_size):
                chunk = [self._prepare(img) for img in images[start:start + self.batch_size]]
                if not chunk:
                    continue
                batch = torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).contiguous().to(self.device)
                feats.append(self.model(batch).detach().cpu().numpy().astype(np.float64))
        if not feats:
            return np.zeros((0, 2048))
        return np.concatenate(feats, axis=0)


def reference_features(folder: str, size: int, extractor: FeatureExtractor, batch_size: int = 64) -> np.ndarray:
    """Features of every image in ``folder`` (sorted by path), preprocessed with :func:`prepare_real_image`."""
    files = list_images(folder)
    if not files:
        raise FileNotFoundError(f"no reference images under {folder}")
    chunks: List[np.ndarray] = []
    for start in range(0, len(files), batch_size):
        images = []
        for path in files[start:start + batch_size]:
            with Image.open(path) as image:
                images.append(prepare_real_image(image, size))
        chunks.append(np.asarray(extractor(images)))
    return np.concatenate(chunks, axis=0)


def reference_statistics(folder: str, size: int, extractor: FeatureExtractor) -> Tuple[np.ndarray, np.ndarray, int]:
    feats = reference_features(folder, size, extractor)
    mu, sigma = moments(feats)
    return mu, sigma, int(feats.shape[0])


def save_statistics(path: str, mu: np.ndarray, sigma: np.ndarray, n: int, size: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, mu=np.asarray(mu, dtype=np.float64), sigma=np.asarray(sigma, dtype=np.float64),
             n=np.asarray(int(n)), size=np.asarray(int(size)), extractor=np.asarray(InceptionExtractor.name))
    os.replace(tmp, path)


def load_statistics(path: str) -> Tuple[np.ndarray, np.ndarray, int]:
    with np.load(path) as data:
        return np.asarray(data["mu"], dtype=np.float64), np.asarray(data["sigma"], dtype=np.float64), int(data["n"])


def stats_filename(size: int) -> str:
    return f"fid_stats_{int(size)}.npz"


def ensure_reference_statistics(stats_path: str, folder: str, size: int, extractor: Optional[FeatureExtractor] = None,
                                device: str = "cuda") -> Tuple[np.ndarray, np.ndarray, int]:
    """Load ``stats_path``; compute it from ``folder`` (and save it) when missing."""
    if os.path.isfile(stats_path):
        return load_statistics(stats_path)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"neither FID statistics {stats_path} nor reference images {folder} exist; "
                                "run python -m stability_gap.t2i.prepare first")
    extractor = extractor or InceptionExtractor(device=device)
    mu, sigma, n = reference_statistics(folder, size, extractor)
    save_statistics(stats_path, mu, sigma, n, size)
    return mu, sigma, n


__all__ = ["InceptionExtractor", "fid_from_features", "fid_from_stats", "moments", "prepare_real_image",
           "reference_features", "reference_statistics", "save_statistics", "load_statistics",
           "ensure_reference_statistics", "stats_filename", "list_images"]

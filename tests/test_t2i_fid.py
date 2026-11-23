"""FID math, reference statistics and real-image preprocessing."""
from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

from stability_gap.t2i.fid import (ensure_reference_statistics, fid_from_features, fid_from_stats, load_statistics,
                                   moments, prepare_real_image)


def test_fid_identities():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 4))
    assert fid_from_features(a, a) == pytest.approx(0.0, abs=1e-9)
    shift = np.array([1.0, -2.0, 0.5, 0.0])
    assert fid_from_features(a, a + shift) == pytest.approx(float(shift @ shift), rel=1e-9)


def test_fid_matches_closed_form_for_diagonal_gaussians():
    mu1, mu2 = np.zeros(3), np.array([1.0, 0.0, 2.0])
    s1, s2 = np.diag([1.0, 4.0, 9.0]), np.diag([4.0, 1.0, 1.0])
    expected = 5.0 + sum(a + b - 2 * np.sqrt(a * b) for a, b in ((1, 4), (4, 1), (9, 1)))
    assert fid_from_stats(mu1, s1, mu2, s2) == pytest.approx(expected)


def test_stats_equal_features_path():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(50, 5)), rng.normal(loc=0.3, size=(80, 5))
    assert fid_from_stats(*moments(a), *moments(b)) == pytest.approx(fid_from_features(a, b))


def test_prepare_real_image_center_crop():
    image = Image.new("RGB", (40, 20), (255, 0, 0))
    image.paste((0, 0, 255), (10, 0, 30, 20))
    out = prepare_real_image(image, 10)
    assert out.size == (10, 10)
    assert out.getpixel((5, 5)) == (0, 0, 255)


def test_reference_statistics_are_computed_once(tmp_path):
    folder = tmp_path / "reference"
    folder.mkdir()
    for i in range(6):
        Image.new("RGB", (16, 12), (10 * i, 20, 30)).save(folder / f"{i:03d}.png")
    calls = []

    def extractor(images):
        calls.append(len(images))
        return np.array([[np.asarray(im, dtype=np.float64)[..., c].mean() for c in range(3)] for im in images])

    path = str(tmp_path / "fid_stats_8.npz")
    mu, sigma, n = ensure_reference_statistics(path, str(folder), 8, extractor)
    assert n == 6 and calls == [6] and os.path.isfile(path)
    mu2, sigma2, n2 = ensure_reference_statistics(path, str(folder), 8, extractor)
    assert calls == [6] and n2 == 6
    np.testing.assert_allclose(mu, mu2)
    np.testing.assert_allclose(sigma, load_statistics(path)[1])
    with pytest.raises(FileNotFoundError):
        ensure_reference_statistics(str(tmp_path / "missing.npz"), str(tmp_path / "nope"), 8, extractor)

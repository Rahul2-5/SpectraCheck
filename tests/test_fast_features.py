"""The demo's fast features must equal the project's own code; generated pictures only."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from aidetect.features import extract_frequency_features, feature_names
from aidetect.io_utils import load_config
from app.backend.fast_features import FastFeatures

PROJECT = Path(__file__).parents[1]


def settings(size=256, **frequency):
    cfg = load_config(PROJECT / "config_r2_blocks.yaml")
    return {**cfg, "image_size": size, "frequency": {**cfg["frequency"], **frequency}}


def patches(side):
    """Pictures with a few smooth shapes, noise, one clear wave, and nothing at all."""
    rng = np.random.default_rng(5)
    noise = rng.standard_normal((side, side))
    wave = np.cos(2 * np.pi * np.arange(side) / 8)
    yield np.clip(0.5 + gaussian_filter(noise, 6) * 3 + 0.02 * noise, 0, 1)
    yield rng.random((side, side))
    yield 0.5 + 0.3 * wave[None] * np.ones((side, 1)) + 0.01 * noise
    yield np.full((side, side), 0.7)
    yield np.zeros((side, side))


@pytest.mark.parametrize("cfg,r0,k_mad", [
    (settings(), 120, 5),
    ({**settings(64), "rapsd_rings": 9}, 20.5, 3),
    (settings(34, hann_window=False, epsilon=1e-9, mad_scale=1.0), 8, 4),
    (settings(64, block_spectrum=None), 8, 3),
])
def test_fast_features_equal_the_project_code(cfg, r0, k_mad):
    fast = FastFeatures(cfg, r0, k_mad)
    for patch in patches(cfg["image_size"]):
        expected = extract_frequency_features(patch, cfg, r0, k_mad)
        found = fast(patch)
        assert found.shape == (len(feature_names(cfg)),)
        np.testing.assert_allclose(found, expected, rtol=2e-4, atol=2e-4)


def test_patches_of_another_size_are_refused():
    with pytest.raises(ValueError, match="256 x 256"):
        FastFeatures(settings(), 120, 5)(np.zeros((255, 255)))
    with pytest.raises(ValueError, match="even image_size"):
        FastFeatures(settings(65), 20, 5)

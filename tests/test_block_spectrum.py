"""Known answers for the averaged block spectra; generated images only."""

import numpy as np
import pandas as pd
import pytest

from aidetect.block_spectrum import (
    block_feature_names,
    block_log_power,
    block_settings,
    block_spectrum_features,
)
from aidetect.feature_extraction import _row_from_summary, summarize_preprocessed_image
from aidetect.features import extract_frequency_features, feature_names
from aidetect.train import make_frequency_matrix

FLOOR = 1.0e-6


def _cfg(**block):
    settings = {"sizes": [8, 16], "max_order": 10, "power_floor": FLOOR, **block}
    return {
        "image_size": 32,
        "rapsd_rings": 8,
        "pixel_baseline_size": 8,
        "frequency": {"hann_window": True, "epsilon": 1.0e-12, "mad_scale": 1.4826, "block_spectrum": settings},
        "extraction": {"peak_k_mad": [3]},
    }


def test_wave_appears_at_its_own_frequency_and_direction():
    waves = np.cos(2 * np.pi * 5 * np.arange(64) / 16)
    across = np.tile(waves, (64, 1))
    mean, _ = block_log_power(across, 16, FLOOR)
    assert np.unravel_index(mean.argmax(), mean.shape) == (0, 5)
    mean, _ = block_log_power(across.T, 16, FLOOR)
    assert np.unravel_index(mean.argmax(), mean.shape) == (5, 0)


def test_white_noise_matches_the_theoretical_mean_and_spread():
    noise = np.random.default_rng(42).standard_normal((256, 256))
    mean, spread = block_log_power(noise, 16, FLOOR)
    inside = np.s_[2:7, 2:7]  # away from the removed mean and the real-valued edge frequencies
    # Power of noise at one frequency is exponentially distributed around the window's energy.
    window_energy = np.square(np.hanning(17)[:-1]).sum() ** 2
    assert mean[inside].mean() == pytest.approx(np.log10(window_energy) - np.euler_gamma / np.log(10), abs=0.02)
    assert spread[inside].mean() == pytest.approx(np.pi / np.sqrt(6) / np.log(10), abs=0.02)


def test_turning_the_image_turns_the_table():
    image = np.random.default_rng(7).random((64, 64))
    for table, turned in zip(block_log_power(image, 8, FLOOR), block_log_power(image.T, 8, FLOOR)):
        np.testing.assert_allclose(turned, table.T, atol=1e-10)


def test_both_diagonal_directions_count_equally():
    rows, columns = np.indices((64, 64))
    falling, rising = (np.cos(2 * np.pi * (sign * 3 * rows + 5 * columns) / 16) for sign in (1, -1))
    for table, mirrored in zip(block_log_power(falling, 16, FLOOR), block_log_power(rising, 16, FLOOR)):
        np.testing.assert_allclose(mirrored, table, atol=1e-6)
    assert np.ptp(block_log_power(falling, 16, FLOOR)[0]) > 1


def test_flat_image_is_finite_with_one_term_per_mean_table():
    cfg = _cfg()
    values = dict(zip(block_feature_names(cfg), block_spectrum_features(np.full((32, 32), 0.5), cfg)))
    # A constant table of log10(floor) = -6 has only its first cosine term: -6 times the table's side.
    assert values.pop("block08_mean_00_00") == pytest.approx(-30.0)
    assert values.pop("block16_mean_00_00") == pytest.approx(-54.0)
    np.testing.assert_allclose(list(values.values()), 0.0, atol=1e-10)


def test_names_are_unique_and_count_only_the_kept_terms():
    names = block_feature_names(_cfg(sizes=[8, 16, 32], max_order=16))
    assert len(names) == len(set(names)) == 2 * (25 + 81 + 153)
    assert names[0] == "block08_mean_00_00" and names[-1] == "block32_spread_16_00"
    assert len(block_feature_names(_cfg(sizes=[8], max_order=1))) == 2 * 3


def test_block_values_follow_the_unchanged_original_features():
    cfg = _cfg()
    plain = {**cfg, "frequency": {k: v for k, v in cfg["frequency"].items() if k != "block_spectrum"}}
    image = np.random.default_rng(3).random((32, 32))
    assert block_settings(plain) is None and block_feature_names(plain) == []
    assert block_spectrum_features(image, plain).size == 0
    before = extract_frequency_features(image, plain, 8, 3)
    after = extract_frequency_features(image, cfg, 8, 3)
    np.testing.assert_array_equal(after[: len(before)], before)
    assert feature_names(cfg) == [*feature_names(plain), *block_feature_names(cfg)]
    assert len(after) == len(feature_names(cfg))


def test_app_and_training_build_the_same_vector():
    cfg = _cfg()
    image = np.random.default_rng(4).random((32, 32))
    row = _row_from_summary(
        {"id": "a", "label": 1, "split": "train", "rel_path": "a.png"}, summarize_preprocessed_image(image, cfg), [3]
    )
    matrix, names = make_frequency_matrix(pd.DataFrame([row]), cfg, r0=8, k_mad=3)
    assert names == feature_names(cfg)
    np.testing.assert_allclose(matrix[0], extract_frequency_features(image, cfg, 8, 3), rtol=1e-12)
    with pytest.raises(ValueError, match="missing 1 block-spectrum"):
        make_frequency_matrix(pd.DataFrame([row]).drop(columns="block08_mean_00_00"), cfg, r0=8, k_mad=3)


@pytest.mark.parametrize("change", [
    {"sizes": []}, {"sizes": [8, 8]}, {"sizes": [7]}, {"sizes": [2]}, {"sizes": 8}, {"sizes": [8.0]},
    {"max_order": 0}, {"max_order": True}, {"power_floor": 0}, {"power_floor": float("nan")}, {"typo": 1},
])
def test_invalid_settings_are_refused(change):
    with pytest.raises(ValueError, match="block_spectrum"):
        block_settings(_cfg(**change))


def test_invalid_images_are_refused():
    for image in (np.zeros((32, 16)), np.zeros(32), np.full((32, 32), np.nan)):
        with pytest.raises(ValueError, match="finite square"):
            block_spectrum_features(image, _cfg())
    with pytest.raises(ValueError, match="must not exceed"):
        block_spectrum_features(np.zeros((8, 8)), _cfg())

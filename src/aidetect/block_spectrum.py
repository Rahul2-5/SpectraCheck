"""Averaged small-block spectra: an opt-in extension of the frequency features.

One FFT of the whole patch gives a single noisy value per frequency. Here the
patch is cut into many half-overlapping blocks, each block gets its own 2D FFT,
and the log power is averaged over the blocks (Welch's method). How much the log
power varies between blocks is kept as well. A 2D cosine transform then describes
each table by its smooth part, because neighbouring frequencies carry almost the
same information and would otherwise drown out small differences.

Configurations without ``frequency.block_spectrum`` get no extra features.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import dctn, rfft2


_TABLES = ("mean", "spread")


class BlockSettings(NamedTuple):
    """Validated ``frequency.block_spectrum`` settings."""

    sizes: tuple[int, ...]
    max_order: int
    power_floor: float


def block_settings(cfg: Mapping[str, object]) -> BlockSettings | None:
    """Return the block settings, or None when the configuration has none."""
    frequency = cfg.get("frequency")
    raw = frequency.get("block_spectrum") if isinstance(frequency, Mapping) else None
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or set(raw) != set(BlockSettings._fields):
        raise ValueError(
            "cfg['frequency']['block_spectrum'] must set exactly: "
            + ", ".join(BlockSettings._fields)
        )
    sizes = raw["sizes"]
    if (
        not isinstance(sizes, Sequence)
        or isinstance(sizes, (str, bytes))
        or not sizes
        or any(isinstance(size, bool) or not isinstance(size, Integral) for size in sizes)
        or any(size < 4 or size % 2 for size in sizes)
        or len(set(sizes)) != len(sizes)
    ):
        raise ValueError("block_spectrum.sizes must list different even sizes of at least 4")
    order = raw["max_order"]
    if isinstance(order, bool) or not isinstance(order, Integral) or order < 1:
        raise ValueError("block_spectrum.max_order must be a positive integer")
    floor = float(raw["power_floor"])
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("block_spectrum.power_floor must be a finite positive number")
    return BlockSettings(tuple(int(size) for size in sizes), int(order), floor)


def _kept_orders(size: int, max_order: int) -> np.ndarray:
    """Mark the cosine-transform terms that describe the smooth part of a table."""
    side = size // 2 + 1
    rows, columns = np.indices((side, side))
    return rows + columns <= max_order


def block_feature_names(cfg: Mapping[str, object]) -> list[str]:
    """Return names in the order used by :func:`block_spectrum_features`."""
    settings = block_settings(cfg)
    if settings is None:
        return []
    return [
        f"block{size:02d}_{table}_{row:02d}_{column:02d}"
        for size in settings.sizes
        for table in _TABLES
        for row, column in np.argwhere(_kept_orders(size, settings.max_order))
    ]


def block_log_power(image: np.ndarray, size: int, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and spread over blocks of log10 power at each frequency.

    Both tables have shape ``(size // 2 + 1, size // 2 + 1)``; entry ``(r, c)`` is
    the frequency ``(r / size, c / size)`` in cycles per pixel. ``floor`` keeps
    perfectly flat blocks, such as a white background, from dominating the mean.
    """
    hop = size // 2
    blocks = sliding_window_view(image, (size, size))[::hop, ::hop].reshape(-1, size, size)
    blocks = blocks - blocks.mean(axis=(1, 2), keepdims=True)
    taper = np.hanning(size + 1)[:-1]
    spectrum = rfft2(blocks * np.outer(taper, taper), axes=(1, 2))
    power = spectrum.real**2 + spectrum.imag**2
    # Rows +r and -r are the same frequency seen in a mirrored image, so they share an entry.
    downward = np.log10(power[:, : hop + 1] + floor)
    upward = np.log10(power[:, (-np.arange(hop + 1)) % size] + floor)
    mean = (downward.mean(axis=0) + upward.mean(axis=0)) / 2
    spread = np.sqrt((downward.var(axis=0) + upward.var(axis=0)) / 2)
    return mean, spread


def block_spectrum_features(x: np.ndarray, cfg: Mapping[str, object]) -> np.ndarray:
    """Return the block features of one preprocessed patch (empty when not configured)."""
    settings = block_settings(cfg)
    if settings is None:
        return np.empty(0, dtype=np.float64)
    image = np.asarray(x, dtype=np.float64)
    if image.ndim != 2 or image.shape[0] != image.shape[1] or not np.isfinite(image).all():
        raise ValueError("x must be a finite square 2D array")
    if max(settings.sizes) > image.shape[0]:
        raise ValueError("block_spectrum.sizes must not exceed the image side")
    values = [
        dctn(table, norm="ortho")[_kept_orders(size, settings.max_order)]
        for size in settings.sizes
        for table in block_log_power(image, size, settings.power_floor)
    ]
    result = np.concatenate(values)
    if not np.isfinite(result).all():
        raise RuntimeError("Block-spectrum features are not finite")
    return result


__all__ = [
    "BlockSettings",
    "block_feature_names",
    "block_log_power",
    "block_settings",
    "block_spectrum_features",
]

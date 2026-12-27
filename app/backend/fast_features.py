"""The frequency features of one patch, about five times faster than the project's own code.

The values are those of ``extract_frequency_features``, up to rounding; the tests compare both.
Only demo-only profiles and their training use this module. The research profiles keep the
project's own code, so that their recorded results can be repeated exactly.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import dctn, rfft2
from scipy.sparse import csr_matrix

from aidetect.block_spectrum import _kept_orders, block_settings
from aidetect.features import _ring_masks, _settings, radius_map


class FastFeatures:
    """Everything that depends on the settings only, so that a patch needs little more than its FFTs.

    A real picture has a symmetric spectrum, so half of it (``rfft2``) is enough. ``index`` says
    where each bin of the full, centred spectrum lies in the flattened half.
    """

    def __init__(self, cfg: Mapping[str, object], r0: float, k_mad: float):
        self.rings, hann_window, self.epsilon, self.mad_scale = _settings(cfg)
        self.side, self.k_mad = int(cfg["image_size"]), float(k_mad)
        if self.side % 2:
            raise ValueError("The fast features need an even image_size")
        side, centre = self.side, self.side // 2
        offset = np.arange(side) - centre
        row, column = np.meshgrid(offset % side, offset % side, indexing="ij")
        mirrored = column > centre
        self.index = np.where(mirrored, -row % side, row) * (centre + 1) + np.where(mirrored, side - column, column)
        self.bins = side * (centre + 1)
        self.window = np.outer(np.hanning(side), np.hanning(side)) if hann_window else 1.0

        radius = radius_map(side)
        self.not_centre = self._weights(radius > 0)
        self.entropy_scale = np.log2(np.count_nonzero(radius > 0))
        parts = [self._weights(radius > r0), self._weights((radius > 0) & (radius <= r0)), self.not_centre]
        rings = [self._weights(mask) / max(1, mask.sum()) for mask in _ring_masks(side, self.rings)]
        # Sparse, because dense products this small keep all processor cores busy without being faster.
        self.sums = csr_matrix(np.stack(parts + rings))
        self._prepare_peaks(offset, radius)

        self.blocks = block_settings(cfg)
        if self.blocks:
            hanning = {size: np.hanning(size + 1)[:-1].astype(np.float32) for size in self.blocks.sizes}
            self.tapers = {size: np.outer(taper, taper) for size, taper in hanning.items()}
            self.kept = {size: _kept_orders(size, self.blocks.max_order) for size in self.blocks.sizes}

    def _weights(self, mask: np.ndarray) -> np.ndarray:
        """How often each bin of the half spectrum counts for a region of the full one."""
        return np.bincount(self.index[mask], minlength=self.bins).astype(float)

    def _prepare_peaks(self, offset: np.ndarray, radius: np.ndarray) -> None:
        """Bins of every one-pixel ring, and the bins in which a peak may lie."""
        centre = self.side // 2
        ring = np.floor(radius).astype(int)
        bins = [self.index[ring == number] for number in range(1, centre + 1)]
        sizes = np.array([len(one) for one in bins])
        self.ring_bins = np.full((centre, sizes.max()), self.bins)  # the rest points at infinity and sorts last
        for number, one in enumerate(bins):
            self.ring_bins[number, : len(one)] = one
        self.middle = np.arange(centre), (sizes - 1) // 2, sizes // 2
        # Opposite bins of a spectrum are equal: the upper half and the right of the middle row are enough.
        upper = slice(0, centre + 1)
        self.upper_half = self.index[: centre + 2]
        self.may_be_peak = (ring[upper] >= 1) & (radius[upper] <= centre)
        self.may_be_peak &= (offset[upper, None] < 0) | (offset[None] > 0)
        self.ring_of = np.clip(ring[upper], 1, centre) - 1

    def _medians(self, values: np.ndarray) -> np.ndarray:
        ordered, (rings, lower, upper) = np.sort(values, axis=1), self.middle
        return (ordered[rings, lower] + ordered[rings, upper]) / 2

    def _peaks(self, power: np.ndarray) -> tuple[int, float]:
        """Number of bins that stand out from their ring, and the height of the highest one."""
        log_power = np.append(np.log(np.maximum(power, self.epsilon)), np.inf)
        rings = log_power[self.ring_bins]
        median = self._medians(rings)
        spread = self.mad_scale * self._medians(np.abs(rings - median[:, None])) + self.epsilon
        half = log_power[self.upper_half]
        around = np.pad(half, 1, constant_values=-np.inf)[:-1]
        largest = np.maximum(np.maximum(around[:-2], around[1:-1]), around[2:])
        largest = np.maximum(np.maximum(largest[:, :-2], largest[:, 1:-1]), largest[:, 2:])
        own = half[:-1]
        chosen = self.may_be_peak & (own >= largest)
        ring = self.ring_of[chosen]
        height = (own[chosen] - median[ring]) / spread[ring]
        height = height[height > self.k_mad]
        return len(height), float(height.max()) if len(height) else 0.0

    def _block_spectra(self, image: np.ndarray) -> list[np.ndarray]:
        """The smooth part of the mean and the spread of the log power over small blocks."""
        image, found = image.astype(np.float32), []
        for size, taper in self.tapers.items():
            half = size // 2
            blocks = sliding_window_view(image, (size, size))[::half, ::half].reshape(-1, size, size)
            spectrum = rfft2((blocks - blocks.mean((1, 2), keepdims=True)) * taper, axes=(1, 2))
            power = spectrum.real**2 + spectrum.imag**2
            log_power = np.log(power + np.float32(self.blocks.power_floor)) * np.float32(1 / np.log(10))
            mean = log_power.mean(0, dtype=np.float64)
            variance = ((log_power - mean.astype(np.float32)) ** 2).mean(0, dtype=np.float64)
            # Rows +r and -r are the same frequency seen in a mirrored image, so they share an entry.
            mean, variance = [(table[: half + 1] + table[-np.arange(half + 1) % size]) / 2 for table in (mean, variance)]
            found += [dctn(table, norm="ortho")[self.kept[size]] for table in (mean, np.sqrt(variance))]
        return found

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """All features of one preprocessed patch, in the order of ``feature_names``."""
        if image.shape != (self.side, self.side):
            raise ValueError(f"A patch must be {self.side} x {self.side}")
        spectrum = rfft2((image - image.mean()) * self.window)
        power = (spectrum.real**2 + spectrum.imag**2).ravel()
        sums, entropy = self.sums @ power, 0.0
        high, low, total = sums[:3]
        if total > self.epsilon:
            share = power / total
            entropy = -(share * np.log2(share + self.epsilon) * self.not_centre).sum() / self.entropy_scale
        return np.concatenate([
            [high / (low + self.epsilon), min(max(entropy, 0.0), 1.0)],
            np.log10(sums[3:] + self.epsilon),
            self._peaks(power),
            *(self._block_spectra(image) if self.blocks else []),
        ])


__all__ = ["FastFeatures"]

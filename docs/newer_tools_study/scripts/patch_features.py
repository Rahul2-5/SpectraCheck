"""The project's 586 frequency features for many 256x256 patches, about four times faster.

The result equals ``preprocess_image`` followed by ``extract_frequency_features`` with
``config_r2_blocks.yaml``, r0=120 and k_mad=5, up to rounding. Run this file to check that:

    python patch_features.py picture1.jpg picture2.png ...
"""

from io import BytesIO
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # the recipe runs one process per processor instead

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from scipy.fft import dctn, rfft2
from scipy.sparse import csr_matrix

SIDE, CENTRE = 256, 128
R0, K_MAD, RINGS = 120, 5, 64
EPSILON, MAD_SCALE = 1e-12, 1.4826
BLOCK_SIDES, MAX_ORDER, POWER_FLOOR = (8, 16, 32), 16, 1e-6

# A real image has a symmetric spectrum, so half of it (rfft2) is enough. INDEX says where
# each bin of the full, centred spectrum lies in the flattened half.
offset = np.arange(SIDE) - CENTRE
radius = np.hypot(offset[:, None], offset[None])
row, column = np.meshgrid(offset % SIDE, offset % SIDE, indexing="ij")
mirrored = column > CENTRE
INDEX = np.where(mirrored, -row % SIDE, row) * (CENTRE + 1) + np.where(mirrored, SIDE - column, column)
BINS = SIDE * (CENTRE + 1)


def weights(mask):
    """How often each bin of the half spectrum counts for a region of the full one."""
    return np.bincount(INDEX[mask], minlength=BINS).astype(float)


window = np.outer(np.hanning(SIDE), np.hanning(SIDE))
high, low, not_dc = weights(radius > R0), weights((radius > 0) & (radius <= R0)), weights(radius > 0)
entropy_scale = np.log2((radius > 0).sum())
edges = np.linspace(1.0, CENTRE + 1.0, RINGS + 1)
ring_masks = [(radius >= inner) & (radius < outer) for inner, outer in zip(edges, edges[1:])]
ring_means = csr_matrix(np.stack([weights(mask) / mask.sum() for mask in ring_masks]))

# Peaks: every one-pixel ring has its own median; the padding is infinite, so it sorts last.
whole_radius = np.floor(radius).astype(int)
ring_bins = [INDEX[whole_radius == r] for r in range(1, CENTRE + 1)]
ring_sizes = np.array([len(bins) for bins in ring_bins])
padded = np.full((CENTRE, ring_sizes.max()), BINS)
for number, bins in enumerate(ring_bins):
    padded[number, : len(bins)] = bins
rings, lower, upper = np.arange(CENTRE), (ring_sizes - 1) // 2, ring_sizes // 2
top_half = INDEX[: CENTRE + 2]
candidates = (whole_radius[: CENTRE + 1] >= 1) & (radius[: CENTRE + 1] <= CENTRE)
candidates &= (offset[: CENTRE + 1, None] < 0) | (offset[None] > 0)
ring_of = np.clip(whole_radius[: CENTRE + 1], 1, CENTRE) - 1

tapers = {s: np.outer(np.hanning(s + 1)[:-1], np.hanning(s + 1)[:-1]).astype(np.float32) for s in BLOCK_SIDES}
kept_orders = {s: np.add.outer(np.arange(s // 2 + 1), np.arange(s // 2 + 1)) <= MAX_ORDER for s in BLOCK_SIDES}


def peaks(log_power):
    """Number of bins that stand out from their ring, and the height of the highest one."""
    ordered = np.sort(np.append(log_power, np.inf)[padded], axis=1)
    median = (ordered[rings, lower] + ordered[rings, upper]) / 2
    distance = np.sort(np.abs(np.append(log_power, np.inf)[padded] - median[:, None]), axis=1)
    mad = (distance[rings, lower] + distance[rings, upper]) / 2
    around = np.full((CENTRE + 3, SIDE + 2), -np.inf)
    around[1:, 1:-1] = log_power[top_half]
    largest = np.maximum(np.maximum(around[:-2], around[1:-1]), around[2:])
    largest = np.maximum(np.maximum(largest[:, :-2], largest[:, 1:-1]), largest[:, 2:])
    own = log_power[top_half][: CENTRE + 1]
    chosen = candidates & (own >= largest)
    ring = ring_of[chosen]
    z = (own[chosen] - median[ring]) / (MAD_SCALE * mad[ring] + EPSILON)
    z = z[z > K_MAD]
    return len(z), z.max() if len(z) else 0


def whole_patch(images):
    """Energy ratio, entropy, 64 ring means and peaks: the 68 features of the first profile."""
    spectrum = rfft2((images - images.mean((1, 2), keepdims=True)) * window, axes=(1, 2))
    power = (spectrum.real**2 + spectrum.imag**2).reshape(len(images), BINS)
    out = np.empty((len(images), 4 + RINGS))
    out[:, 0] = power @ high / (power @ low + EPSILON)
    total = power @ not_dc
    share = power / np.maximum(total, EPSILON)[:, None]
    entropy = -(share * np.log2(share + EPSILON)) @ not_dc / entropy_scale
    out[:, 1] = np.where(total > EPSILON, np.clip(entropy, 0, 1), 0)
    out[:, 2 : 2 + RINGS] = np.log10((ring_means @ power.T).T + EPSILON)
    out[:, 2 + RINGS :] = [peaks(log_power) for log_power in np.log(np.maximum(power, EPSILON))]
    return out


def averaged_blocks(images):
    """Mean and spread of the log spectra of small overlapping blocks, smoothed: 518 values."""
    rows = []
    for image in images.astype(np.float32):
        parts = []
        for side, taper in tapers.items():
            half = side // 2
            blocks = sliding_window_view(image, (side, side))[::half, ::half].reshape(-1, side, side)
            spectrum = rfft2((blocks - blocks.mean((1, 2), keepdims=True)) * taper, axes=(1, 2))
            power = spectrum.real**2 + spectrum.imag**2
            log_power = np.log(power + np.float32(POWER_FLOOR)) * np.float32(1 / np.log(10))
            mean = log_power.mean(0, dtype=np.float64)
            variance = ((log_power - mean.astype(np.float32)) ** 2).mean(0, dtype=np.float64)
            mirror = -np.arange(half + 1) % side
            for table in (mean, variance):
                folded = (table[: half + 1] + table[mirror]) / 2
                folded = np.sqrt(folded) if table is variance else folded
                parts.append(dctn(folded, norm="ortho")[kept_orders[side]])
        rows.append(np.concatenate(parts))
    return np.array(rows)


def treated(patch):
    """The project's treatment of a patch: one JPEG save (quality 96, 4:4:4), grey, 0 to 1."""
    stream = BytesIO()
    patch.save(stream, "JPEG", quality=96, subsampling=0, optimize=False, progressive=False)
    return np.asarray(Image.open(stream).convert("L"), np.float64) / 255


def features(patches):
    """A list of 256x256 RGB patches -> one row of 586 features per patch."""
    images = np.stack([treated(patch) for patch in patches])
    return np.concatenate([whole_patch(images), averaged_blocks(images)], axis=1).astype(np.float32)


def compare_with_project(paths):
    """Print the largest difference to the project's own code on real pictures."""
    from aidetect.features import extract_frequency_features
    from aidetect.io_utils import load_config
    from aidetect.preprocess import preprocess_image

    cfg = load_config(Path(__file__).resolve().parents[3] / "config_r2_blocks.yaml")
    patches, expected = [], []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        left, top = (rgb.width - SIDE) // 2, (rgb.height - SIDE) // 2
        patches.append(rgb.crop((left, top, left + SIDE, top + SIDE)))
        stream = BytesIO()
        patches[-1].save(stream, "PNG")
        expected.append(extract_frequency_features(preprocess_image(stream.getvalue(), cfg), cfg, R0, K_MAD))
    print(f"{len(paths)} patches, largest difference {np.abs(features(patches) - np.array(expected)).max():.1e}")


if __name__ == "__main__":
    compare_with_project(sys.argv[1:])

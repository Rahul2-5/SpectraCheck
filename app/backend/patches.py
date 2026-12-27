"""Several fixed patches per image: an opt-in setting of demo-only profiles.

The picture is decoded once. A patch is cut without scaling and stored without loss, so
``preprocess_image`` stays the only preprocessing step and treats it like the centre patch of
any other image.
Profiles without a ``demo`` section keep that single centre patch.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from io import BytesIO
from numbers import Real
import struct

from PIL import Image, ImageOps

from aidetect.preprocess import R2_PREPROCESS_VERSION


def _is_position(value: object) -> bool:
    return (
        isinstance(value, Sequence)
        and len(value) == 2
        and all(isinstance(share, Real) and not isinstance(share, bool) and 0 <= share <= 1 for share in value)
    )


def patch_positions(cfg: Mapping[str, object]) -> list[tuple[float, float]] | None:
    """Return the configured shares of the free width and height, or None for the centre patch only."""
    demo = cfg.get("demo")
    if demo is None:
        return None
    raw = demo.get("patch_positions") if isinstance(demo, Mapping) else None
    if not isinstance(raw, list) or not raw or not all(map(_is_position, raw)):
        raise ValueError("demo.patch_positions must list pairs of shares from 0 to 1")
    if cfg.get("preprocess") != R2_PREPROCESS_VERSION:
        raise ValueError("demo.patch_positions needs the fixed-patch preprocessing (version 2)")
    return [(float(x), float(y)) for x, y in raw]


def patch_grid(cfg: Mapping[str, object]) -> int:
    """Return the step in pixels at which patches may start; 1 allows every place.

    JPEG and WebP store a picture in blocks. A patch that starts between two blocks looks
    different to the model from one that starts on a block, so all of them start on a block.
    """
    grid = (cfg.get("demo") or {}).get("patch_grid", 1)
    if isinstance(grid, bool) or not isinstance(grid, int) or grid < 1:
        raise ValueError("demo.patch_grid must be a positive whole number of pixels")
    return grid


def cut_patches(
    payload: bytes, positions: Sequence[tuple[float, float]], side: int, grid: int = 1
) -> tuple[list[int], list[bytes]]:
    """Cut the centre patch and then the patches at ``positions``, each different one once.

    Every patch starts at the last multiple of ``grid`` before its position. Positions
    fall together on small images. The counts say how many positions each patch stands for,
    so a weighted mean covers every position. The plain centre patch counts 0 if it does
    not start on the grid.
    """
    patches = []
    try:
        with Image.open(BytesIO(payload)) as image:
            ImageOps.exif_transpose(image, in_place=True)
            free_width, free_height = image.width - side, image.height - side
            if min(free_width, free_height) < 0:
                raise ValueError(f"Image smaller than target: a patch needs {side} x {side} pixels")
            counts = Counter({(free_width // 2, free_height // 2): 0})
            counts.update((int(x * free_width) // grid * grid, int(y * free_height) // grid * grid)
                          for x, y in positions)
            for left, top in counts:
                stream = BytesIO()
                image.crop((left, top, left + side, top + side)).convert("RGB").save(stream, format="PPM")
                patches.append(stream.getvalue())
    except (OSError, SyntaxError, TypeError, struct.error) as exc:  # Pillow's errors for damaged files
        raise ValueError("Unable to decode image: corrupt or unsupported image") from exc
    return list(counts.values()), patches


__all__ = ["cut_patches", "patch_grid", "patch_positions"]

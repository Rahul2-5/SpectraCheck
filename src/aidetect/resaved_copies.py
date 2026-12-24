"""Re-saved copies of images, so that file history cannot stand in for the answer.

Every real photo in this dataset was already a JPEG and every AI image a PNG. A
model can score well by noticing that, and then miss an AI image that somebody
saved as a JPEG. Copies of BOTH classes are therefore cropped and saved the way
photos and website images are, then go through the shared preprocessing like any
other image.

Training copies are used for training. Validation copies are only scored and
reported; they never choose a model or a setting. The test split gets no copies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from io import BytesIO
import json
from numbers import Integral
from typing import Any, NamedTuple

import numpy as np
from PIL import Image, ImageOps, JpegImagePlugin

from aidetect.audit import estimate_jpeg_quality


# "photo" repeats one real training photo's size, quality and colour subsampling.
# "web" takes the size from such a photo and a lower quality, as websites often do.
# The order numbers the random streams, so it is part of the recorded result.
COPY_SETS = ("train_photo", "train_web", "val_photo", "val_web")


class SaveSettings(NamedTuple):
    """How one copy is cropped and saved."""

    width: int
    height: int
    quality: int
    subsampling: int
    place: tuple[float, float] | None = None  # share of the free space; None is centred


class ResavedCopies(NamedTuple):
    """One set of copies: its name, and the settings for each image ID."""

    name: str
    settings: dict[str, SaveSettings]

    def digest(self) -> str:
        """Fingerprint the settings, so resumed work cannot mix different copies."""
        rows = [[identifier, *settings] for identifier, settings in sorted(self.settings.items())]
        return hashlib.sha256(json.dumps([self.name, rows]).encode("utf-8")).hexdigest()


def copy_settings(cfg: Mapping[str, Any]) -> tuple[tuple[int, int], int] | None:
    """Return the web quality range and subsampling, or None when copies are off."""
    extraction = cfg.get("extraction")
    raw = extraction.get("resaved_copies") if isinstance(extraction, Mapping) else None
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or set(raw) != {"web_quality", "web_subsampling"}:
        raise ValueError(
            "cfg['extraction']['resaved_copies'] must set exactly: web_quality, web_subsampling"
        )
    quality, subsampling = raw["web_quality"], raw["web_subsampling"]
    if (
        not isinstance(quality, Sequence)
        or isinstance(quality, (str, bytes))
        or len(quality) != 2
        or any(isinstance(item, bool) or not isinstance(item, Integral) for item in quality)
        or not 1 <= quality[0] <= quality[1] <= 100
    ):
        raise ValueError("resaved_copies.web_quality must be two JPEG qualities, lowest first")
    if isinstance(subsampling, bool) or subsampling not in (0, 1, 2):
        raise ValueError("resaved_copies.web_subsampling must be 0, 1 or 2")
    return (int(quality[0]), int(quality[1])), int(subsampling)


def photo_save_settings(payload: bytes) -> SaveSettings:
    """Read how an original real photo was saved, from its JPEG header."""
    with Image.open(BytesIO(payload)) as image:
        if image.format != "JPEG":
            raise ValueError("Re-saved copies need real training photos that are JPEG files")
        quality, _ = estimate_jpeg_quality(image.quantization)
        # Greyscale and unusual layouts report -1; saving in full colour detail loses nothing.
        subsampling = max(JpegImagePlugin.get_sampling(image), 0)
        width, height = image.size
        if image.getexif().get(0x0112) in (5, 6, 7, 8):  # stored sideways
            width, height = height, width
    return SaveSettings(width, height, quality, subsampling)


def plan_copies(
    name: str, ids: Sequence[str], photos: Sequence[SaveSettings], cfg: Mapping[str, Any]
) -> ResavedCopies:
    """Draw settings for one set of copies, the same way for both classes.

    ``photos`` must come from real TRAINING photos. Labels are not an input, so a
    copy cannot depend on its class. Training copies are placed at random in the
    image. Validation copies are centred like the originals, so only the way the
    file was saved differs.
    """
    configured = copy_settings(cfg)
    if configured is None:
        raise ValueError("This configuration has no re-saved copies")
    if name not in COPY_SETS:
        raise ValueError(f"Re-saved copies must be one of {COPY_SETS}, not {name!r}")
    identifiers = sorted(str(identifier) for identifier in ids)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Re-saved copies need unique image IDs")
    if not photos:
        raise ValueError("Re-saved copies need at least one real training photo")
    (lowest, highest), web_subsampling = configured
    split, kind = name.split("_")
    rng = np.random.default_rng([int(cfg["seed"]), COPY_SETS.index(name)])
    settings = {}
    for identifier in identifiers:
        photo = photos[int(rng.integers(len(photos)))]
        if kind == "web":
            photo = photo._replace(
                quality=int(rng.integers(lowest, highest + 1)), subsampling=web_subsampling
            )
        if split == "train":
            photo = photo._replace(place=(float(rng.random()), float(rng.random())))
        settings[identifier] = photo
    return ResavedCopies(name, settings)


def resave(payload: bytes, settings: SaveSettings) -> bytes:
    """Crop an image to a photo's size, without scaling, and save it as one JPEG."""
    with Image.open(BytesIO(payload)) as image:
        image.load()
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    width, height = min(settings.width, rgb.width), min(settings.height, rgb.height)
    across, down = rgb.width - width, rgb.height - height
    if settings.place is None:
        left, top = across // 2, down // 2
    else:
        left, top = (int(share * (free + 1)) for share, free in zip(settings.place, (across, down)))
    stream = BytesIO()
    rgb.crop((left, top, left + width, top + height)).save(
        stream, format="JPEG", quality=settings.quality, subsampling=settings.subsampling
    )
    return stream.getvalue()


__all__ = [
    "COPY_SETS",
    "ResavedCopies",
    "SaveSettings",
    "copy_settings",
    "photo_save_settings",
    "plan_copies",
    "resave",
]

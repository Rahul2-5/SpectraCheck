"""Re-saved copies of images, so that file history cannot stand in for the answer.

Every real photo in this dataset was already a JPEG and every AI image a PNG. A
model can score well by noticing that, and then miss an AI image that somebody
saved as a JPEG. Copies of BOTH classes are therefore cropped and saved the way
photos and website images are, then go through the shared preprocessing like any
other image.

Training copies are used for training. Validation copies are only scored and
reported; they never choose a model or a setting. The test split gets no copies.

Large images need more. The shared preprocessing keeps one small patch of each
image, and very few real photos here are large, so a model hardly learns what a
patch of a camera photo looks like. Extra patches are therefore drawn from the
large training images, as many for each class.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from io import BytesIO
import json
from numbers import Integral
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, JpegImagePlugin

from aidetect.audit import estimate_jpeg_quality


# "photo" repeats one real training photo's size, quality and colour subsampling.
# "web" takes the size from such a photo and a lower quality, as websites often do.
# The order numbers the random streams, so it is part of the recorded result.
COPY_SETS = ("train_photo", "train_web", "val_photo", "val_web")
# The extra patches. A copy set has one row per image; this set can have several.
PATCH_SET = "train_patches"


class SaveSettings(NamedTuple):
    """How one copy is cropped and saved."""

    width: int
    height: int
    quality: int | None  # None keeps the pixels exactly as they are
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


def patch_settings(cfg: Mapping[str, Any]) -> tuple[int, int] | None:
    """Return the patches per class and the size limit, or None when they are off."""
    extraction = cfg.get("extraction")
    raw = extraction.get("large_image_patches") if isinstance(extraction, Mapping) else None
    if raw is None:
        return None
    names = ("per_class", "min_whole_patches")
    if not isinstance(raw, Mapping) or set(raw) != set(names):
        raise ValueError(f"cfg['extraction']['large_image_patches'] must set exactly: {', '.join(names)}")
    values = [raw[name] for name in names]
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in values):
        raise ValueError("large_image_patches values must be positive integers")
    if copy_settings(cfg) is None:
        raise ValueError("large_image_patches also needs resaved_copies")
    return int(values[0]), int(values[1])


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


def plan_patches(images: pd.DataFrame, cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, ResavedCopies]:
    """Draw extra patches from the large TRAINING images, as many for each class.

    An image takes part when it holds enough separate patches. The patches are
    spread evenly over those images and placed at random. Half of them are saved
    like a website image; the others keep their pixels. Returns one row per patch,
    with its own ID and otherwise the image it comes from, and the settings.
    """
    configured = patch_settings(cfg)
    if configured is None:
        raise ValueError("This configuration has no extra patches")
    if images.empty or set(images["split"].astype(str)) != {"train"}:
        raise ValueError("Extra patches may only come from training images")
    per_class, min_whole = configured
    (lowest, highest), web_subsampling = copy_settings(cfg)
    side = int(cfg["image_size"])
    whole = (images["source_width"] // side) * (images["source_height"] // side)
    rng = np.random.default_rng([int(cfg["seed"]), len(COPY_SETS)])
    rows, settings = [], {}
    for label in (0, 1):
        large = images[images["label"].astype(int).eq(label) & whole.ge(min_whole)].sort_values("id")
        if large.empty:
            raise ValueError(f"No training image with label {label} holds {min_whole} separate patches")
        sources = np.resize(rng.permutation(len(large)), per_class)
        like_website = rng.permutation(per_class) % 2 == 1
        for number, (source, website) in enumerate(zip(sources, like_website)):
            image = large.iloc[source].to_dict()
            identifier = f"{image['id']}_patch{number:05d}"
            place = (float(rng.random()), float(rng.random()))
            quality = int(rng.integers(lowest, highest + 1)) if website else None
            rows.append({**image, "id": identifier})
            settings[identifier] = SaveSettings(side, side, quality, web_subsampling, place)
    return pd.DataFrame(rows), ResavedCopies(PATCH_SET, settings)


def resave(payload: bytes, settings: SaveSettings) -> bytes:
    """Crop an image, without scaling, and save it as one JPEG or with unchanged pixels."""
    with Image.open(BytesIO(payload)) as image:
        image.load()
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    width, height = min(settings.width, rgb.width), min(settings.height, rgb.height)
    across, down = rgb.width - width, rgb.height - height
    if settings.place is None:
        left, top = across // 2, down // 2
    else:
        left, top = (int(share * (free + 1)) for share, free in zip(settings.place, (across, down)))
    crop = rgb.crop((left, top, left + width, top + height))
    stream = BytesIO()
    if settings.quality is None:
        crop.save(stream, format="PNG")
    else:
        crop.save(stream, format="JPEG", quality=settings.quality, subsampling=settings.subsampling)
    return stream.getvalue()


__all__ = [
    "COPY_SETS",
    "PATCH_SET",
    "ResavedCopies",
    "SaveSettings",
    "copy_settings",
    "patch_settings",
    "photo_save_settings",
    "plan_copies",
    "plan_patches",
    "resave",
]

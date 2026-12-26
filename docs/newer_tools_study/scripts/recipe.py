"""Turn a folder of images into training or check measurements, both classes treated alike.

    python recipe.py train OUTPUT FOLDER...
    python recipe.py added OUTPUT FOLDER...    only the last two training versions
    python recipe.py check OUTPUT FOLDER...

Each FOLDER holds images and an ``index.csv`` with the columns ``file``, ``label`` ("real" or
anything else for AI) and ``model`` (AI tool or photo source). The result is ``OUTPUT.npy``
(images x versions x patches x 586 features) and ``OUTPUT.csv``.

Why several versions: photos are nearly always JPEG files and AI images often PNG files, so a
model can score well by recognising the file type. Every image is therefore also saved again.
Why patches start at multiples of 16: JPEG and WebP store a picture in blocks. AI images have
even sizes, so patches at plain quarter points lie on those blocks; in most photos they do not.
An earlier version of this recipe missed that, and its model relied on it.

Training versions, five patches each:
  asis     the original file
  resaved  saved as JPEG (60%) or WebP (40%), quality 60 to 95
  shrunk   shrunk by a random factor if it is large, then JPEG, WebP or (20%) not saved again
  web      like on a website: at most 768 to 1600 pixels, WebP (60%) or JPEG, quality 70 to 95
  chat     like a photo from a chat app: at most 640 to 1600 pixels, JPEG quality 50 to 82 with
           half the colour detail; in 40% of the copies saved that way a second time
  An image without any JPEG or WebP history is first saved as JPEG in half of these copies.
  Half of the copies lose up to 15 pixels at the left and top before saving, and in 30% of all
  versions the patches are moved by up to 15 pixels.
Check versions, five patches each: asis; JPEG 90; JPEG 80; WebP 80; chat (at most 1600 pixels,
JPEG 75); small (at most 1024 pixels, not saved); cropped (JPEG 85, cropped by 1 to 15 pixels,
JPEG 85); shot (shrunk by a factor of 0.6 to 0.9 and moved, like a screenshot); web (at most 1024
pixels, WebP 85); phone (at most 960 pixels, JPEG 70 with half the colour detail).
"""

from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import os
from pathlib import Path
import sys
import zlib

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from patch_features import SIDE, features

GRID = 16
PLACES = [(0.5, 0.5), (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)]
WEBSITE_SIDE = 1600
ADDED_VERSIONS = ("web", "chat")
TRAIN_VERSIONS = ("asis", "resaved", "shrunk", *ADDED_VERSIONS)
CHECK_VERSIONS = ("asis", "jpeg90", "jpeg80", "webp80", "chat", "small", "cropped", "shot", "web", "phone")
FILTERS = Image.Resampling
Image.MAX_IMAGE_PIXELS = None  # phone photos can be very large


def load(source):
    with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def has_compression_history(source):
    with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as image:
        return image.format in ("JPEG", "MPO", "WEBP")


def save(image, how):
    """Save and reopen. ``how`` is None or (format, quality, JPEG colour subsampling)."""
    if how is None:
        return image
    kind, quality, subsampling = how
    options = {"subsampling": subsampling} if kind == "JPEG" else {"method": 4}
    stream = BytesIO()
    image.save(stream, kind, quality=quality, **options)
    return Image.open(BytesIO(stream.getvalue())).convert("RGB")


def smallest_side(image):
    """The longest side may shrink to this, so that a patch still fits into the shortest one."""
    return max(512, SIDE * max(image.size) / min(image.size) + 1)


def patches(image, scale, how, resample=FILTERS.LANCZOS, move=(0, 0)):
    """The five patches of the image after shrinking it by ``scale`` and saving it as told.

    WebP adapts to the whole picture, so all of it is saved, at most at website size. For JPEG
    only the blocks around a patch are saved, which gives exactly the same pixels much faster.
    """
    if how and how[0] == "WEBP":
        scale = min(scale, max(WEBSITE_SIDE, smallest_side(image)) / max(image.size))
        if scale < 1:
            image = image.resize((round(image.width * scale), round(image.height * scale)), resample)
        image, scale, how = save(image, how), 1, None
    size = image.size if scale >= 1 else tuple(round(side * scale) for side in image.size)
    stretch = [old / new for old, new in zip(image.size, size)]
    result = []
    for place in PLACES:
        start = [
            min(length - SIDE, int(share * (length - SIDE)) // GRID * GRID + extra)
            for share, length, extra in zip(place, size, move)
        ]
        if how is None and scale >= 1:
            result.append(image.crop((*start, start[0] + SIDE, start[1] + SIDE)))
            continue
        first = [max(0, value // GRID * GRID - GRID) for value in start]
        last = [min(length, value + SIDE + 2 * GRID) for value, length in zip(start, size)]
        if scale >= 1:
            region = image.crop((*first, *last))
        else:
            box = [value * factor for value, factor in zip(first, stretch)]
            box += [min(length, value * factor) for value, factor, length in zip(last, stretch, image.size)]
            region = image.resize((last[0] - first[0], last[1] - first[1]), resample, box=tuple(box))
        left, top = start[0] - first[0], start[1] - first[1]
        result.append(save(region, how).crop((left, top, left + SIDE, top + SIDE)))
    return result


def random_save(rng, unsaved_share):
    draw, quality = rng.random(), int(rng.integers(60, 96))
    if draw < unsaved_share:
        return None
    if draw < unsaved_share + 0.4 * (1 - unsaved_share):
        return "WEBP", quality, 0
    return "JPEG", quality, int(rng.choice([0, 2, 2]))


def random_move(rng, share):
    return tuple(int(value) for value in rng.integers(0, GRID, 2)) if rng.random() < share else (0, 0)


def crop_corner(image, move):
    if move == (0, 0) or min(image.width - move[0], image.height - move[1]) < SIDE:
        return image
    return image.crop((*move, *image.size))


def size_factor(image, side):
    """How much to shrink so that the longest side is at most ``side`` and a patch still fits."""
    return min(1.0, max(side, smallest_side(image)) / max(image.size))


def added_patches(image, name):
    """The patches of the versions web and chat. They have their own random numbers."""
    rng = np.random.default_rng(zlib.crc32(f"added {name}".encode()))

    def any_side(low, high):
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    side = float(rng.choice([1024, 1200, 1280, 1600])) if rng.random() < 0.5 else any_side(768, 1600)
    quality = int(rng.integers(70, 96))
    how = ("WEBP", quality, 0) if rng.random() < 0.6 else ("JPEG", quality, int(rng.choice([0, 2])))
    found = patches(image, size_factor(image, side), how, move=random_move(rng, 0.2))
    side = float(rng.choice([1280, 1600])) if rng.random() < 0.3 else any_side(640, 1600)
    scale, how = size_factor(image, side), ("JPEG", int(rng.integers(50, 83)), 2)
    resample = rng.choice([FILTERS.LANCZOS, FILTERS.BICUBIC, FILTERS.BILINEAR])
    if rng.random() < 0.4:
        small = tuple(round(length * scale) for length in image.size)
        image, scale = save(image.resize(small, resample) if scale < 1 else image, how), 1.0
        how = ("JPEG", int(rng.integers(60, 86)), 2)
    return found + patches(image, scale, how, resample, random_move(rng, 0.2))


def added_versions(source, name):
    """The versions web and chat x five patches x features, or None if the image is too small."""
    image = load(source)
    if min(image.size) < SIDE:
        return None
    return features(added_patches(image, name)).reshape(len(ADDED_VERSIONS), len(PLACES), -1)


def training_versions(source, name):
    """Five versions x five patches x features, or None for an image that is too small."""
    image = load(source)
    if min(image.size) < SIDE:
        return None
    rng = np.random.default_rng(zlib.crc32(name.encode()))  # the same image always gives the same copies
    fresh = not has_compression_history(source)
    found = patches(image, 1, None, move=random_move(rng, 0.3))
    for shrink in (False, True):
        copy = image
        if fresh and rng.random() < 0.5:
            copy = save(image, ("JPEG", int(rng.integers(75, 98)), int(rng.choice([0, 2, 2]))))
        copy = crop_corner(copy, random_move(rng, 0.5))
        longest, smallest = max(copy.size), smallest_side(copy)
        scale = 1.0
        if shrink and longest > smallest:
            scale = float(np.exp(rng.uniform(np.log(smallest), np.log(longest)))) / longest
        how = random_save(rng, 0.2 if shrink else 0.0)
        resample = rng.choice([FILTERS.LANCZOS, FILTERS.BICUBIC, FILTERS.BILINEAR])
        found += patches(copy, scale, how, resample, random_move(rng, 0.3))
    found += added_patches(image, name)
    return features(found).reshape(len(TRAIN_VERSIONS), len(PLACES), -1)


def check_versions(source, name):
    """Ten versions x five patches x features, or None for an image that is too small."""
    image = load(source)
    if min(image.size) < SIDE + GRID:
        return None
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    longest, smallest = max(image.size), smallest_side(image)

    def off_grid():
        return tuple(int(value) for value in rng.integers(1, GRID, 2))

    found = patches(image, 1, None) + patches(image, 1, ("JPEG", 90, 2)) + patches(image, 1, ("JPEG", 80, 2))
    found += patches(image, 1, ("WEBP", 80, 0)) + patches(image, size_factor(image, 1600), ("JPEG", 75, 2))
    found += patches(image, size_factor(image, 1024), None)
    found += patches(crop_corner(save(image, ("JPEG", 85, 2)), off_grid()), 1, ("JPEG", 85, 2))
    scale = max(float(rng.uniform(0.6, 0.9)), min(1.0, smallest / longest))
    found += patches(image, scale, None, FILTERS.BICUBIC, off_grid())
    found += patches(image, size_factor(image, 1024), ("WEBP", 85, 0))
    found += patches(image, size_factor(image, 960), ("JPEG", 70, 2))
    return features(found).reshape(len(CHECK_VERSIONS), len(PLACES), -1)


MODES = {"train": training_versions, "added": added_versions, "check": check_versions}


def one_image(job):
    path, mode = job
    try:
        return MODES[mode](path, Path(path).name)
    except Exception as error:  # a damaged download must not stop the run
        print("skipped", path, type(error).__name__, error, flush=True)
        return None


def main():
    mode, output, *folders = sys.argv[1:]
    if mode not in MODES or not folders:
        raise SystemExit(__doc__)
    tables = [pd.read_csv(Path(folder) / "index.csv").assign(folder=folder) for folder in folders]
    images = pd.concat(tables, ignore_index=True)
    images["y"] = (images["label"] != "real").astype(int)
    jobs = [(str(Path(folder) / file), mode) for folder, file in zip(images["folder"], images["file"])]
    with ProcessPoolExecutor(int(os.environ.get("PROCS", os.cpu_count()))) as pool:
        rows = list(pool.map(one_image, jobs, chunksize=8))
    used = [row is not None for row in rows]
    np.save(output + ".npy", np.stack([row for row in rows if row is not None]))
    images[used].to_csv(output + ".csv", index=False)
    print(f"{sum(used)} of {len(images)} images saved to {output}.npy")


if __name__ == "__main__":
    main()

"""Turn a folder of images into training or check measurements, both classes treated alike.

    python recipe.py train OUTPUT FOLDER...
    python recipe.py added OUTPUT FOLDER...    only the last four training versions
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
  posted   like in a social network: in 40% first an upload copy of at most 1600 to 2560 pixels, then
           at most 600 to 2048 pixels, in 40% sharpened, and saved as WebP, JPEG or (10%) not at all
  edited   a part of at most 1600 pixels, in 40% of a smaller copy: enlarged by a factor of 1.05 to
           2.5 (60%), like in a screenshot, or slightly blurred (20%), noisy (10%) or tilted (10%);
           then saved as JPEG or WebP or (45%) not saved
  An image without any JPEG or WebP history is first saved as JPEG in half of resaved and shrunk.
  Half of the copies lose up to 15 pixels at the left and top before saving, and in 30% of all
  versions the patches are moved by up to 15 pixels.
Check versions, five patches each: asis; JPEG 90; JPEG 80; WebP 80; chat (at most 1600 pixels,
JPEG 75); small (at most 1024 pixels, not saved); cropped (JPEG 85, cropped by 1 to 15 pixels,
JPEG 85); shot (shrunk by a factor of 0.6 to 0.9 and moved, like a screenshot); web (at most 1024
pixels, WebP 85); phone (at most 960 pixels, JPEG 70 with half the colour detail); posted (at most
1080 pixels, sharpened, JPEG 80 with half the colour detail); enlarged (at most 1024 pixels, then
enlarged by half, not saved); blurred (at most 1024 pixels, blurred by one pixel, not saved).
"""

from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import os
from pathlib import Path
import sys
import zlib

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one process per processor is used instead

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))  # for the demo's own code

from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
from app.backend.fast_features import FastFeatures

CONFIG = load_config(PROJECT / "config_newer_tools.yaml")
MEASURE = FastFeatures(CONFIG, r0=120, k_mad=5)  # the choice of config_r2_blocks.yaml
SIDE = CONFIG["image_size"]
GRID = 16
PLACES = [(0.5, 0.5), (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)]
WEBSITE_SIDE = 1600
EDITED_SIDE = 1600
ADDED_VERSIONS = ("web", "chat", "posted", "edited")
TRAIN_VERSIONS = ("asis", "resaved", "shrunk", *ADDED_VERSIONS)
CHECK_VERSIONS = ("asis", "jpeg90", "jpeg80", "webp80", "chat", "small", "cropped", "shot", "web", "phone", "posted",
                  "enlarged", "blurred")
FILTERS = Image.Resampling
Image.MAX_IMAGE_PIXELS = None  # phone photos can be very large


def features(patches):
    """One row of features per RGB patch, prepared and measured exactly as in the demo."""
    rows = []
    for patch in patches:
        stream = BytesIO()
        patch.save(stream, "PPM")
        rows.append(MEASURE(preprocess_image(stream.getvalue(), CONFIG)))
    return np.array(rows, np.float32)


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


def resized(image, side, resample):
    """The whole picture with a longest side of at most ``side``, but never too small for a patch."""
    scale = size_factor(image, side)
    return image if scale >= 1 else image.resize(tuple(max(SIDE, round(length * scale)) for length in image.size), resample)


def posted_patches(image, name):
    """The patches of the version posted, with its own random numbers."""
    rng = np.random.default_rng(zlib.crc32(f"posted {name}".encode()))
    if rng.random() < 0.4:
        upload = "JPEG", int(rng.integers(80, 96)), int(rng.choice([0, 2]))
        image = save(resized(image, float(rng.choice([1600, 1920, 2048, 2560])), FILTERS.LANCZOS), upload)
    side = float(np.exp(rng.uniform(np.log(600), np.log(2048))))
    if rng.random() < 0.6:
        side = float(rng.choice([640, 750, 828, 960, 1024, 1080, 1200, 1280, 1440, 1600]))
    image = resized(image, side, rng.choice([FILTERS.LANCZOS, FILTERS.BICUBIC, FILTERS.BILINEAR, FILTERS.BOX, FILTERS.HAMMING]))
    if rng.random() < 0.4:
        radius, percent = float(rng.uniform(0.4, 1.2)), int(rng.integers(30, 121))
        image = image.filter(ImageFilter.UnsharpMask(radius, percent, int(rng.choice([0, 0, 1, 2]))))
    draw, how = rng.random(), None
    if draw < 0.45:
        how = "WEBP", int(rng.integers(65, 91)), 0
    elif draw < 0.9:
        how = "JPEG", int(rng.integers(60, 93)), int(rng.choice([0, 2, 2, 2]))
    return patches(image, 1, how, move=random_move(rng, 0.3))


def edited_patches(image, name):
    """The patches of the version edited, with its own random numbers."""
    rng = np.random.default_rng(zlib.crc32(f"edited {name}".encode()))
    if rng.random() < 0.4:
        side = float(np.exp(rng.uniform(np.log(480), np.log(1600))))
        image = save(resized(image, side, FILTERS.LANCZOS), random_save(rng, 0.2))
    kind, factor = rng.random(), float(np.exp(rng.uniform(np.log(1.05), np.log(2.5))))
    size = [min(length, int(EDITED_SIDE / factor if kind < 0.6 else EDITED_SIDE)) for length in image.size]
    left, top = (int(rng.integers(0, length - part + 1)) for length, part in zip(image.size, size))
    image = image.crop((left, top, left + size[0], top + size[1]))
    if kind < 0.6:
        resample = rng.choice([FILTERS.LANCZOS, FILTERS.BICUBIC, FILTERS.BILINEAR])
        image = image.resize([round(length * factor) for length in size], resample)
    elif kind < 0.8:
        image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.4, 1.8))))
    elif kind < 0.9:
        noise = rng.normal(0, rng.uniform(1, 8), (size[1], size[0], int(rng.choice([1, 3]))))
        image = Image.fromarray(np.clip(np.asarray(image) + noise, 0, 255).round().astype(np.uint8))
    else:
        angle = float(rng.uniform(0.5, 8) * rng.choice([-1, 1]))
        edges = [int(np.ceil(length * abs(np.sin(np.radians(angle))) / 2)) + 1 for length in size[::-1]]
        if min(length - 2 * edge for length, edge in zip(size, edges)) >= SIDE:  # the corners get empty
            image = image.rotate(angle, FILTERS.BICUBIC).crop((*edges, size[0] - edges[0], size[1] - edges[1]))
    return patches(image, 1, random_save(rng, 0.45), move=random_move(rng, 0.3))


def added_patches(image, name):
    """The patches of the versions web, chat, posted and edited. The first two share their random numbers."""
    rng, original = np.random.default_rng(zlib.crc32(f"added {name}".encode())), image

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
    found += patches(image, scale, how, resample, random_move(rng, 0.2))
    return found + posted_patches(original, name) + edited_patches(original, name)


def added_versions(source, name):
    """The added versions x five patches x features, or None if the image is too small."""
    image = load(source)
    if min(image.size) < SIDE:
        return None
    return features(added_patches(image, name)).reshape(len(ADDED_VERSIONS), len(PLACES), -1)


def training_versions(source, name):
    """Seven versions x five patches x features, or None for an image that is too small."""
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


def posted_check(image):
    """The check version posted."""
    small = resized(image, 1080, FILTERS.BICUBIC).filter(ImageFilter.UnsharpMask(0.6, 60, 0))
    return patches(small, 1, ("JPEG", 80, 2))


def edited_check(image):
    """The check versions enlarged and blurred."""
    small = resized(image, 1024, FILTERS.BICUBIC)
    large = small.resize([round(1.5 * length) for length in small.size], FILTERS.BICUBIC)
    return patches(large, 1, None) + patches(small.filter(ImageFilter.GaussianBlur(1)), 1, None)


def check_versions(source, name):
    """Thirteen versions x five patches x features, or None for an image that is too small."""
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
    found += posted_check(image) + edited_check(image)
    return features(found).reshape(len(CHECK_VERSIONS), len(PLACES), -1)


def only(make):
    """Single versions, for images whose other versions are measured already."""

    def measure(source, name):
        image = load(source)
        return None if min(image.size) < SIDE else features(make(image, name)).reshape(-1, len(PLACES), 586)

    return measure


MODES = {
    "train": training_versions,
    "added": added_versions,
    "check": check_versions,
    "posted": only(posted_patches),
    "edited": only(edited_patches),
    "posted_check": only(lambda image, _: posted_check(image)),
    "edited_check": only(lambda image, _: edited_check(image)),
}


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

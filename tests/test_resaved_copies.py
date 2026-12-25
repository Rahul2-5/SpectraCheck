"""Re-saved copies: same procedure for both classes, training photos only, no test copies."""

from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin
import pyarrow.parquet as pq
import pytest

from aidetect.feature_extraction import (
    extract_split_features,
    read_feature_batches,
    summarize_preprocessed_image,
    training_photo_settings,
)
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import (
    COPY_SETS,
    SaveSettings,
    copy_settings,
    patch_settings,
    photo_save_settings,
    plan_copies,
    plan_patches,
    resave,
)

PHOTOS = [SaveSettings(500, 375, 96, 0), SaveSettings(400, 600, 75, 2)]


def _cfg(**copies):
    return {
        "seed": 42,
        "image_size": 32,
        "rapsd_rings": 8,
        "pixel_baseline_size": 8,
        "batch_size": 3,
        "frequency": {"hann_window": True, "epsilon": 1.0e-12, "mad_scale": 1.4826},
        "extraction": {"peak_k_mad": [3], "resaved_copies": {"web_quality": [60, 95], "web_subsampling": 2, **copies}},
    }


def _encoded(image, kind="PNG", **options):
    stream = BytesIO()
    image.save(stream, format=kind, **options)
    return stream.getvalue()


def _position_image(width, height):
    """Red counts the column and green the row, so a crop shows where it came from."""
    rows, columns = np.indices((height, width))
    return Image.fromarray(np.dstack([columns, rows, np.zeros_like(rows)]).astype(np.uint8))


def test_copies_imitate_training_photos_and_websites():
    ids = [f"image-{index}" for index in range(300)]
    plans = {name: plan_copies(name, ids, PHOTOS, _cfg()).settings for name in COPY_SETS}
    for name, settings in plans.items():
        assert set(settings) == set(ids)
        assert {(copy.width, copy.height) for copy in settings.values()} == {(500, 375), (400, 600)}
        # Validation copies keep the original's centre, so only the saving differs.
        assert all((copy.place is None) == name.startswith("val") for copy in settings.values())
        kinds = {(copy.quality, copy.subsampling) for copy in settings.values()}
        if name.endswith("photo"):
            assert kinds == {(96, 0), (75, 2)}
        else:
            assert {subsampling for _, subsampling in kinds} == {2}
            assert (min(kinds)[0], max(kinds)[0]) == (60, 95)


def test_every_set_draws_its_photos_independently():
    def first_widths(name):
        return tuple(plan_copies(name, ["a"], PHOTOS, {**_cfg(), "seed": seed}).settings["a"].width for seed in range(20))

    assert len({first_widths(name) for name in COPY_SETS}) == len(COPY_SETS)


def test_plan_is_repeatable_and_ignores_row_order():
    first = plan_copies("train_web", ["a", "b", "c"], PHOTOS, _cfg())
    again = plan_copies("train_web", ["c", "a", "b"], PHOTOS, _cfg())
    assert first == again and first.digest() == again.digest()
    assert first.digest() != plan_copies("train_web", ["a", "b", "c"], PHOTOS, {**_cfg(), "seed": 1}).digest()


def test_test_images_and_bad_requests_get_no_copies():
    for name in ("test_photo", "test_web", "train", "train_other"):
        with pytest.raises(ValueError, match="must be one of"):
            plan_copies(name, ["a"], PHOTOS, _cfg())
    with pytest.raises(ValueError, match="unique"):
        plan_copies("train_web", ["a", "a"], PHOTOS, _cfg())
    with pytest.raises(ValueError, match="at least one real training photo"):
        plan_copies("train_web", ["a"], [], _cfg())
    without = _cfg()
    del without["extraction"]["resaved_copies"]
    assert copy_settings(without) is None
    with pytest.raises(ValueError, match="no re-saved copies"):
        plan_copies("train_web", ["a"], PHOTOS, without)


@pytest.mark.parametrize("change", [
    {"web_quality": [95, 60]}, {"web_quality": [0, 95]}, {"web_quality": [60, 101]}, {"web_quality": [60]},
    {"web_quality": 60}, {"web_quality": [60.5, 95]}, {"web_subsampling": 3}, {"web_subsampling": True}, {"typo": 1},
])
def test_invalid_copy_settings_are_refused(change):
    with pytest.raises(ValueError, match="resaved_copies"):
        copy_settings(_cfg(**change))


@pytest.mark.parametrize("place,left,top", [(None, 20, 15), ((0.0, 0.0), 0, 0), ((0.9999, 0.9999), 40, 30)])
def test_resave_crops_without_scaling_and_saves_as_asked(place, left, top):
    saved = resave(_encoded(_position_image(200, 110)), SaveSettings(160, 80, 100, 0, place))
    with Image.open(BytesIO(saved)) as copy:
        assert copy.format == "JPEG" and copy.size == (160, 80)
        assert JpegImagePlugin.get_sampling(copy) == 0
        pixels = np.asarray(copy, dtype=float)
    assert pixels[..., 0].mean(axis=0) == pytest.approx(np.arange(left, left + 160), abs=2)
    assert pixels[..., 1].mean(axis=1) == pytest.approx(np.arange(top, top + 80), abs=2)


def test_resave_never_enlarges_a_small_image():
    with Image.open(BytesIO(resave(_encoded(_position_image(50, 40)), PHOTOS[1]))) as copy:
        assert copy.size == (50, 40)
        assert photo_save_settings(resave(_encoded(_position_image(50, 40)), PHOTOS[1])) == SaveSettings(50, 40, 75, 2)


def test_photo_settings_come_from_the_jpeg_header():
    image = _position_image(48, 36)
    assert photo_save_settings(_encoded(image, "JPEG", quality=83, subsampling=1)) == SaveSettings(48, 36, 83, 1)
    grey = photo_save_settings(_encoded(image.convert("L"), "JPEG", quality=90))
    assert (grey.quality, grey.subsampling) == (90, 0)
    exif = Image.Exif()
    exif[0x0112] = 6
    sideways = photo_save_settings(_encoded(image, "JPEG", quality=83, subsampling=1, exif=exif))
    assert (sideways.width, sideways.height) == (36, 48)
    with pytest.raises(ValueError, match="JPEG"):
        photo_save_settings(_encoded(image))


def _images(root, split="train"):
    """Two real JPEG photos and two AI PNG images, like the real data."""
    root.mkdir()
    rng, rows = np.random.default_rng(5), []
    for index in range(4):
        image = Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
        name = f"{index}.jpg" if index < 2 else f"{index}.png"
        image.save(root / name, **({"quality": 90, "subsampling": 0} if index < 2 else {}))
        rows.append({"id": f"i{index}", "label": int(index >= 2), "group_id": f"g{index}", "split": split, "rel_path": name})
    return pd.DataFrame(rows)


def test_extraction_stores_copies_apart_and_resumes_only_the_same_copies(tmp_path):
    cfg, data = _cfg(), tmp_path / "data"
    rows = _images(data)
    photos = training_photo_settings(rows, data)
    assert photos == [SaveSettings(64, 48, 90, 0)] * 2
    copies = plan_copies("train_web", rows["id"], photos, cfg)

    def extract(**changes):
        options = dict(data_root=data, features_root=tmp_path / "features", cfg=cfg, split="train",
                       config_digest="c", splits_digest="s", copies=copies)
        return extract_split_features(changes.pop("rows", rows), **{**options, **changes})

    result = extract()
    assert (result["split"], result["rows"], result["written_batches"]) == ("train_web", 4, 2)
    assert [path.name for path in (tmp_path / "features").iterdir()] == ["train_web"]
    batch = tmp_path / "features/train_web/batch_00000.parquet"
    assert pq.read_metadata(batch).metadata[b"aidetect_copies_sha256"] == copies.digest().encode()
    frame = read_feature_batches(tmp_path / "features", "train_web").set_index("id")
    assert list(frame["split"].unique()) == ["train"]
    expected = summarize_preprocessed_image(
        preprocess_image(resave((data / "3.png").read_bytes(), copies.settings["i3"]), cfg), cfg)
    assert frame.loc["i3", "entropy"] == expected["entropy"]
    np.testing.assert_array_equal(frame.loc["i3", [f"pixel_{i:04d}" for i in range(64)]].to_numpy(float), expected["pixel"])

    assert extract()["skipped_batches"] == 2
    with pytest.raises(ValueError, match="aidetect_copies_sha256"):
        extract(copies=plan_copies("train_web", rows["id"], photos, {**cfg, "seed": 1}))
    with pytest.raises(ValueError, match="do not belong"):
        extract(copies=plan_copies("val_web", rows["id"], photos, cfg))
    with pytest.raises(ValueError, match="exactly the supplied rows"):
        extract(rows=rows.iloc[:3])


def _patch_cfg(per_class=400, min_whole_patches=4):
    cfg = _cfg()
    cfg["extraction"]["large_image_patches"] = {"per_class": per_class, "min_whole_patches": min_whole_patches}
    return cfg


def _sizes(*sizes, split="train"):
    """Training images as (label, width, height); the preprocessing keeps 32 x 32 pixels."""
    return pd.DataFrame([{"id": f"i{n}", "label": label, "split": split, "source_width": w, "source_height": h}
                         for n, (label, w, h) in enumerate(sizes)])


def test_extra_patches_come_from_large_images_with_equal_numbers_per_class():
    # i0 holds one whole patch and i3 three; the others hold four or more.
    images = _sizes((0, 60, 48), (0, 64, 64), (0, 128, 96), (0, 100, 40), (1, 64, 64), (1, 64, 95))
    rows, patches = plan_patches(images, _patch_cfg())
    assert rows["label"].value_counts().to_dict() == {0: 400, 1: 400}
    assert rows["id"].is_unique and set(rows["id"]) == set(patches.settings)
    source = rows["id"].str.split("_patch").str[0].value_counts()
    assert source.to_dict() == {"i1": 200, "i2": 200, "i4": 200, "i5": 200}  # spread evenly
    for label in (0, 1):  # the same treatment for both classes
        kinds = [patches.settings[name] for name in rows.loc[rows["label"].eq(label), "id"]]
        assert all((kind.width, kind.height) == (32, 32) and kind.place is not None for kind in kinds)
        web = [kind.quality for kind in kinds if kind.quality is not None]
        assert len(web) == 200 and (min(web), max(web)) == (60, 95)
        assert len({kind.place for kind in kinds}) == 400
    for name in source.index:  # every image gives both kinds
        share = np.mean([kind.quality is None for patch, kind in patches.settings.items() if patch.startswith(name)])
        assert 0.3 < share < 0.7
    again, same = plan_patches(images.sample(frac=1, random_state=1), _patch_cfg())
    assert same == patches and again["id"].tolist() == rows["id"].tolist()
    assert plan_patches(images, {**_patch_cfg(), "seed": 1})[1].digest() != patches.digest()


def test_extra_patches_need_large_training_images():
    large = (0, 64, 64), (1, 64, 64)
    with pytest.raises(ValueError, match="only come from training images"):
        plan_patches(_sizes(*large, split="val"), _patch_cfg())
    with pytest.raises(ValueError, match="label 1 holds 4 separate patches"):
        plan_patches(_sizes(large[0], (1, 64, 63)), _patch_cfg())
    with pytest.raises(ValueError, match="no extra patches"):
        plan_patches(_sizes(*large), _cfg())
    assert patch_settings(_cfg()) is None and patch_settings(_patch_cfg(7, 4)) == (7, 4)


@pytest.mark.parametrize("change", [
    {"per_class": 0}, {"per_class": True}, {"min_whole_patches": 2.5}, {"typo": 1},
])
def test_invalid_patch_settings_are_refused(change):
    cfg = _patch_cfg()
    cfg["extraction"]["large_image_patches"].update(change)
    with pytest.raises(ValueError, match="large_image_patches"):
        patch_settings(cfg)
    without_copies = _patch_cfg()
    del without_copies["extraction"]["resaved_copies"]
    with pytest.raises(ValueError, match="also needs resaved_copies"):
        patch_settings(without_copies)


def test_a_patch_can_keep_its_pixels_exactly():
    image = _position_image(200, 110)
    with Image.open(BytesIO(resave(_encoded(image), SaveSettings(32, 32, None, 2, (0.5, 0.0))))) as patch:
        assert patch.format == "PNG"
        np.testing.assert_array_equal(np.asarray(patch), np.asarray(image)[:32, 84:116])


def test_only_training_photos_can_be_imitated(tmp_path):
    rows = _images(tmp_path / "data", split="val")
    with pytest.raises(ValueError, match="only imitate training photos"):
        training_photo_settings(rows, tmp_path / "data")

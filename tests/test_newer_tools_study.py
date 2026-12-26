"""The scripts and lists in docs/newer_tools_study; generated images only, no download."""

import contextlib
import hashlib
import importlib
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.ndimage import gaussian_filter

from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image

PROJECT = Path(__file__).parents[1]
STUDY = PROJECT / "docs/newer_tools_study"


@pytest.fixture
def script(monkeypatch):
    """Import one of the study's scripts by name."""
    monkeypatch.syspath_prepend(STUDY / "scripts")
    return importlib.import_module


def picture(width, height, seed=1):
    noise = np.random.default_rng(seed).standard_normal((height, width, 3))
    smooth = gaussian_filter(noise, (4, 4, 0)) * 8
    return Image.fromarray(np.clip(128 + 40 * smooth + 6 * noise, 0, 255).astype(np.uint8))


def encoded(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def test_fast_features_equal_the_project_code(script):
    cfg = load_config(PROJECT / "config_r2_blocks.yaml")
    patches = [picture(256, 256, seed) for seed in range(3)]
    expected = [extract_frequency_features(preprocess_image(encoded(patch), cfg), cfg, 120, 5) for patch in patches]
    np.testing.assert_allclose(script("patch_features").features(patches), expected, rtol=1e-4, atol=1e-4)


def test_patches_lie_on_the_blocks_and_equal_a_fully_saved_file(script):
    recipe, how = script("recipe"), ("JPEG", 80, 2)
    image = picture(701, 533)
    whole = recipe.save(image, how)
    for patch, place in zip(recipe.patches(image, 1, how), recipe.PLACES):
        left, top = (int(share * (length - 256)) // 16 * 16 for share, length in zip(place, image.size))
        np.testing.assert_array_equal(np.asarray(patch), np.asarray(whole.crop((left, top, left + 256, top + 256))))


def test_every_image_gets_the_same_versions_again(script):
    recipe, payload = script("recipe"), encoded(picture(300, 280))
    first = recipe.training_versions(payload, "a.png")
    assert first.shape == (len(recipe.TRAIN_VERSIONS), 5, 586) and np.isfinite(first).all()
    np.testing.assert_array_equal(first, recipe.training_versions(payload, "a.png"))
    assert recipe.check_versions(payload, "a.png").shape == (len(recipe.CHECK_VERSIONS), 5, 586)
    assert recipe.training_versions(encoded(picture(255, 300)), "b.png") is None


def test_added_versions_are_the_last_training_versions(script):
    recipe, payload = script("recipe"), encoded(picture(300, 280))
    added = recipe.added_versions(payload, "a.png")
    assert added.shape == (len(recipe.ADDED_VERSIONS), 5, 586)
    np.testing.assert_array_equal(added, recipe.training_versions(payload, "a.png")[-len(recipe.ADDED_VERSIONS) :])
    assert recipe.added_versions(encoded(picture(255, 300)), "b.png") is None


def test_shrinking_always_leaves_room_for_a_patch(script):
    recipe = script("recipe")
    for size, side, longest in (((4000, 3000), 640, 640), ((4000, 1000), 640, 1025), ((600, 500), 640, 600)):
        image = Image.new("RGB", size)
        factor = recipe.size_factor(image, side)
        assert max(size) * factor == pytest.approx(longest)
        assert round(min(size) * factor) >= 256


def write_parts(folder, values, labels):
    """Two parts, as recipe.py writes them; the third feature tells the classes apart."""
    for number, part in enumerate((slice(0, 50), slice(50, None))):
        np.save(folder / f"part{number}.npy", values[part])
        names = [f"some/folder/{index:03}.png" for index in range(len(labels))[part]]
        sources = [f"source {index % 3}" for index in range(len(labels))[part]]
        pd.DataFrame({"file": names, "model": sources, "y": labels[part]}).to_csv(folder / f"part{number}.csv", index=False)
    return [str(folder / "part0"), str(folder / "part1")]


def test_training_writes_the_three_parts_of_the_model(script, tmp_path, monkeypatch):
    train = script("train")
    monkeypatch.setattr(train, "NETWORKS", dict.fromkeys(("patch", "image"), {"layers": (8,), "alpha": 0.1, "epochs": 100}))
    labels = np.random.default_rng(0).permutation(np.arange(300) % 2)
    values = np.random.default_rng(1).normal(size=(300, 3, 5, 6)).astype(np.float32)
    values[..., 2] += 6 * labels[:, None, None]
    prefixes = write_parts(tmp_path, values, labels)
    monkeypatch.setattr(sys, "argv", ["train.py", str(tmp_path / "model.joblib"), *prefixes])
    train.main()
    model = joblib.load(tmp_path / "model.joblib")
    assert {name: part.n_features_in_ for name, part in model.items()} == {"patch": 6, "image": 12, "vote": 2}
    found = model["vote"].predict(train.scores(model, values).reshape(-1, 2))
    assert (found == labels.repeat(3)).mean() > 0.95
    with pytest.raises(ValueError, match="listed twice"):
        train.load([prefixes[0], prefixes[0]])


def test_images_without_all_versions_are_trained_with_those_they_have(script, tmp_path, monkeypatch, capsys):
    train = script("train")
    monkeypatch.setattr(train, "NETWORKS", dict.fromkeys(("patch", "image"), {"layers": (8,), "alpha": 0.1, "epochs": 60}))
    labels = np.random.default_rng(0).permutation(np.arange(300) % 2)
    values = np.random.default_rng(1).normal(size=(300, 3, 5, 6)).astype(np.float32)
    values[..., 2] += 6 * labels[:, None, None]
    prefixes = write_parts(tmp_path, values, labels)
    np.save(tmp_path / "part0.npy", values[:50, :2])  # the first part has no third version
    loaded, images = train.load(prefixes)
    assert loaded.shape == values.shape and list(images["y"]) == list(labels)
    assert np.isnan(loaded[:50, 2]).all() and np.isfinite(loaded[50:]).all()
    monkeypatch.setattr(sys, "argv", ["train.py", str(tmp_path / "model.joblib"), *prefixes])
    train.main()
    model = joblib.load(tmp_path / "model.joblib")
    found = model["vote"].predict(train.scores(model, values).reshape(-1, 2))
    assert (found == labels.repeat(3)).mean() > 0.95
    assert "300 images" in capsys.readouterr().out


def test_both_classes_count_the_same(script):
    images = pd.DataFrame({"y": [1] * 9 + [0] * 5, "model": ["a"] * 8 + ["b"] + ["photo"] * 5})
    weight = script("train").image_weights(images, np.ones(14, bool))
    assert weight[:9].sum() == pytest.approx(weight[9:].sum())
    assert weight[8] > weight[0]  # the image of a rare tool counts more


def test_both_classes_count_the_same_in_every_version(script):
    labels, version = np.array([1, 1, 1, 0, 1, 0, 0]), np.array([0, 0, 0, 0, 1, 1, 1])
    before = np.array([1, 2, 1, 1, 3, 1, 2])
    after = script("train").balance_versions(before, labels, version)
    for number in (0, 1):
        rows = version == number
        assert after[rows & (labels == 1)].sum() == pytest.approx(after[rows & (labels == 0)].sum())
        assert after[rows].sum() == pytest.approx(before[rows].sum())  # the version itself counts as before
    assert after[1] == pytest.approx(2 * after[0])  # and so do the images of one class among each other


def test_download_keeps_listed_images_only(script, tmp_path, monkeypatch):
    collect = script("collect")
    names = {hashlib.sha256(payload).hexdigest()[:20] + ".jpg": payload for payload in (b"one", b"two")}
    listed = pd.DataFrame({"file": list(names), "label": "real", "model": "spaq", "source": "spaq", "part": ""})
    listed.to_csv(tmp_path / "training_images.csv.gz", index=False)
    monkeypatch.setattr(collect, "__file__", str(tmp_path / "scripts/collect.py"))
    monkeypatch.setattr(collect, "phone_photos", lambda: iter([b"one", b"not listed", b"two"]))
    monkeypatch.setattr(sys, "argv", ["collect.py", str(tmp_path / "images")])
    collect.main()
    folder = tmp_path / "images/spaq"
    assert {path.name: path.read_bytes() for path in folder.glob("*.jpg")} == names
    assert list(pd.read_csv(folder / "index.csv")["file"]) == list(names)
    (folder / next(iter(names))).unlink()
    monkeypatch.setattr(collect, "phone_photos", lambda: iter([b"changed"]))
    with pytest.raises(SystemExit, match="1 images were not found"):
        collect.main()


def test_new_sources_are_read_from_the_listed_places(script, monkeypatch):
    collect, asked = script("collect"), []

    class Files:
        def __init__(self, token):
            assert token is False

        def open(self, path, block_size):
            asked.append(path)
            return contextlib.nullcontext(path)

        def cat_file(self, path):
            return path.encode()

    class Table:
        def __init__(self, stream):
            pass

        def read_row_group(self, group, columns):
            asked.append((group, columns))
            row = {"image1": {"bytes": b"one"}, "image2": None, "jpg": b"photo"}
            return pa.Table.from_pylist([{column: row[column] for column in columns}])

    monkeypatch.setattr(collect, "HfFileSystem", Files)
    monkeypatch.setattr(collect.pq, "ParquetFile", Table)
    wanted = pd.DataFrame({"part": ["data/a.parquet#2", "data/a.parquet#2"]})
    assert list(collect.payloads("rapidata", wanted)) == [b"one"]  # the part is read once
    assert list(collect.payloads("flickr", wanted)) == [b"photo"]
    assert asked[0].endswith("/data/a.parquet") and asked[1] == (2, ["image1", "image2"])
    wanted = pd.DataFrame({"part": ["someone/pictures@abc/x.png"]})
    assert list(collect.payloads("newer_tools", wanted)) == [b"datasets/someone/pictures@abc/x.png"]


def test_earlier_sources_are_read_from_their_archives(script, monkeypatch, tmp_path):
    collect = script("collect")
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
        archive.writestr("in/1.png", b"zipped")
        archive.writestr("in/2.png", b"not listed")
    with tarfile.open(tmp_path / "b.tar.gz", "w:gz") as archive:
        for name in ("1.jpg", "2.jpg", "3.jpg"):
            member = tarfile.TarInfo(name)
            member.size = len(name)
            archive.addfile(member, BytesIO(name.encode()))
    pq.write_table(pa.table({"image": [{"bytes": b"first"}, {"bytes": b"second"}]}), tmp_path / "c.parquet",
                   row_group_size=1)
    pq.write_table(pa.table({"images": [[{"bytes": b"third"}, {"bytes": b"fourth"}]]}), tmp_path / "e.parquet")
    (tmp_path / "d.jpg").write_bytes(b"alone")

    class Files:
        def __init__(self, token):
            assert token is False

        def open(self, path, block_size):
            return (tmp_path / path.removeprefix("datasets/")).open("rb")

    monkeypatch.setattr(collect, "HfFileSystem", Files)
    monkeypatch.setattr(collect.urllib.request, "urlopen", lambda url, timeout: Path(url).open("rb"))
    wanted = pd.DataFrame({"part": ["a.zip#in/1.png", f"{tmp_path}/b.tar.gz#2.jpg", "c.parquet#1", "c.parquet#1",
                                    f"{tmp_path}/d.jpg"]})
    assert sorted(collect.payloads("earlier_checks", wanted)) == [b"2.jpg", b"alone", b"second", b"zipped"]
    wanted = pd.DataFrame({"part": ["e.parquet#0"]})
    assert list(collect.payloads("made_by_people", wanted)) == [b"third", b"fourth"]


def test_project_list_leaves_out_validation_and_test_images(script, tmp_path):
    (tmp_path / "audit").mkdir()
    splits = {"id": ["a", "b", "c", "d"], "label": [0, 1, 0, 1], "split": ["train", "train", "val", "test"]}
    pd.DataFrame(splits).to_csv(tmp_path / "splits.csv", index=False)
    paths = [f"main/{name}.jpg" for name in "abcd"]
    pd.DataFrame({"id": splits["id"], "rel_path": paths}).to_csv(tmp_path / "audit/active_manifest.csv", index=False)
    script("collect").list_project_images(tmp_path, tmp_path / "list")
    images = pd.read_csv(tmp_path / "list/index.csv")
    assert [Path(name).name for name in images["file"]] == ["a.jpg", "b.jpg"]
    assert list(images["label"]) == ["real", "fake"]


def test_check_saves_answers_and_refusals(script, tmp_path, monkeypatch):
    check = script("check")
    (tmp_path / "good.png").write_bytes(b"good")
    (tmp_path / "small.png").write_bytes(b"small")
    (tmp_path / "marked.png").write_bytes(b"marked")

    class Service:
        def analyze(self, payload):
            if payload == b"small":
                raise ValueError("too small")
            notes = {"file_notes": {"ai_mark": "a note", "camera": None}, "picture_probability": 0.1}
            return {"label": "Real", "ai_probability": 0.25, **(notes if payload == b"marked" else {})}

    monkeypatch.setattr(check, "service", Service())
    assert check.answer(tmp_path / "good.png") == ("Real", 0.25, 0.25, "", "")
    assert check.answer(tmp_path / "marked.png") == ("Real", 0.25, 0.1, "ai_mark", "")
    assert check.answer(tmp_path / "small.png") == ("", None, None, "", "too small")


def test_saved_lists_match_the_reported_results():
    trained = pd.read_csv(STUDY / "training_images.csv.gz", keep_default_na=False)
    checked = pd.read_csv(STUDY / "check_images.csv.gz")
    assert not trained["file"].duplicated().any()
    earlier = pd.read_csv(STUDY / "earlier_check_images.csv.gz")
    names = {name.split(".")[0] for name in checked["file"]}
    for used in (trained, earlier):
        assert not names & {name.split(".")[0] for name in used["file"]}
    results = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))["groups"]
    record = json.loads((PROJECT / "artifacts/newer_tools/model_record.json").read_text(encoding="utf-8"))
    assert record["learned_from"]["ai_images"] == (trained["label"] == "fake").sum()
    assert record["learned_from"]["real_photos"] == (trained["label"] == "real").sum()
    scored = checked.dropna(subset=["score_new"])
    groups = {
        "All AI images": scored[scored["label"] != "real"],
        "All real photos": scored[(scored["label"] == "real") & (scored["group"] != "graphics")],
        "All pictures made by people that are no photos": scored[scored["group"] == "graphics"],
    }
    for name, images in groups.items():
        assert len(images) == results[name]["images"]
        for model in ("new", "picture", "before"):
            right = (images[f"score_{model}"] > 0.5) == (images["label"] != "real")
            assert round(100 * right.mean(), 1) == results[name][f"right_{model}"]

"""The scripts and lists in docs/newer_tools_study; generated images only, no download."""

import hashlib
import importlib
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import types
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


def test_the_recipe_measures_like_the_project_code(script):
    cfg = load_config(PROJECT / "config_r2_blocks.yaml")
    patches = [picture(256, 256, seed) for seed in range(3)]
    expected = [extract_frequency_features(preprocess_image(encoded(patch), cfg), cfg, 120, 5) for patch in patches]
    np.testing.assert_allclose(script("recipe").features(patches), expected, rtol=1e-4, atol=1e-4)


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


@pytest.mark.parametrize("size", [(257, 300), (640, 480), (2100, 300), (1700, 2300)])
def test_edited_copies_are_whole_pictures(script, size):
    recipe, plain = script("recipe"), Image.new("RGB", size, (200, 200, 200))
    for number in range(30):
        patches = recipe.edited_patches(plain, f"{number}.png")
        assert [patch.size for patch in patches] == [(256, 256)] * 5
        assert all(abs(np.asarray(patch).astype(float) - 200).max() < 45 for patch in patches)  # no empty corner


def test_enlarged_copies_have_lost_the_finest_detail(script):
    recipe = script("recipe")
    image = picture(700, 500)
    finest = {}
    for name, patch in zip(("enlarged", "blurred"), recipe.edited_check(image)[::5]):
        spectrum = np.abs(np.fft.fft2(np.asarray(patch.convert("L")) - 128.0)) ** 2
        finest[name] = spectrum[96:160, 96:160].mean()
    original = np.abs(np.fft.fft2(np.asarray(image.crop((0, 0, 256, 256)).convert("L")) - 128.0)) ** 2
    assert all(0 < value < original[96:160, 96:160].mean() / 10 for value in finest.values())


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


def small_teams(train, monkeypatch):
    settings = {"layers": (8, 4), "left_out": 0.2, "decay": 1e-4, "epochs": 300}
    monkeypatch.setattr(train, "NETWORKS", dict.fromkeys(("patch", "image"), settings))
    monkeypatch.setattr(train, "TEAM", 2)


def test_training_writes_the_three_parts_of_the_model(script, tmp_path, monkeypatch):
    train = script("train")
    small_teams(train, monkeypatch)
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
        train.Images([prefixes[0], prefixes[0]])


def test_images_without_all_versions_are_trained_with_those_they_have(script, tmp_path, monkeypatch, capsys):
    train = script("train")
    small_teams(train, monkeypatch)
    labels = np.random.default_rng(0).permutation(np.arange(300) % 2)
    values = np.random.default_rng(1).normal(size=(300, 3, 5, 6)).astype(np.float32)
    values[..., 2] += 6 * labels[:, None, None]
    prefixes = write_parts(tmp_path, values, labels)
    np.save(tmp_path / "part0.npy", values[:50, :2])  # the first part has no third version
    images = train.Images(prefixes)
    assert list(images.table["y"]) == list(labels)
    assert images.measured[:, :2].all() and list(images.measured[:, 2]) == [False] * 50 + [True] * 250
    for image, version, read in images.pieces(images.measured):
        np.testing.assert_array_equal(read, values[image, version])
    monkeypatch.setattr(sys, "argv", ["train.py", str(tmp_path / "model.joblib"), *prefixes])
    train.main()
    model = joblib.load(tmp_path / "model.joblib")
    found = model["vote"].predict(train.scores(model, values).reshape(-1, 2))
    assert (found == labels.repeat(3)).mean() > 0.95
    assert "300 images" in capsys.readouterr().out


def test_a_network_learns_and_leaves_units_out(script):
    train = script("train")
    rows = np.random.default_rng(3).normal(size=(4000, 6)).astype(np.float32)
    labels = (np.abs(rows[:, 0]) + rows[:, 1] > 1).astype(int)  # a line cannot separate these
    even = np.ones(3000)
    settings = {"seed": 1, "layers": (32, 8), "decay": 1e-5, "epochs": 200}
    networks = [train.one_network([train.fit_network(rows[:3000], labels[:3000], even, left_out=share, **settings)])
                for share in (0.0, 0.0, 0.3)]
    answers = [train.log_odds(network, rows[3000:]) for network in networks]
    assert all(((answer > 0) == labels[3000:]).mean() > 0.93 for answer in answers)
    np.testing.assert_array_equal(answers[0], answers[1])  # the same start and order give the same network
    assert not np.array_equal(answers[0], answers[2])


def test_rows_with_more_weight_decide(script):
    train = script("train")
    rows, labels = np.zeros((5120, 3), np.float32), np.arange(5120) % 2
    weight = np.where(labels == 1, 3.0, 1.0)
    network = train.one_network([train.fit_network(rows, labels, weight, 1, (4,), 0.0, 0.0, 300)])
    assert train.log_odds(network, rows[:1])[0] == pytest.approx(np.log(3), abs=0.2)


def test_a_team_scores_the_mean_of_its_networks(script):
    train = script("train")
    rng = np.random.default_rng(5)
    rows, labels = rng.normal(size=(1500, 6)).astype(np.float32), rng.integers(0, 2, 1500)
    team = [train.fit_network(rows, labels, np.ones(1500), seed, (12, 5), 0.1, 0.0, 3) for seed in (1, 2, 3)]
    alone = [train.log_odds(train.one_network([member]), rows) for member in team]
    assert np.std(alone, 0).max() > 0.01
    np.testing.assert_allclose(train.log_odds(train.one_network(team), rows), np.mean(alone, 0), atol=1e-4)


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
    monkeypatch.setattr(collect, "from_archive", lambda address: iter([b"one", b"not listed", b"two"]))
    monkeypatch.setattr(sys, "argv", ["collect.py", str(tmp_path / "images")])
    collect.main()
    folder = tmp_path / "images/spaq"
    assert {path.name: path.read_bytes() for path in folder.glob("*.jpg")} == names
    assert list(pd.read_csv(folder / "index.csv")["file"]) == list(names)
    (folder / next(iter(names))).unlink()
    monkeypatch.setattr(collect, "from_archive", lambda address: iter([b"changed"]))
    with pytest.raises(SystemExit, match="1 images were not found"):
        collect.main()


@pytest.fixture
def public_files(script, tmp_path, monkeypatch):
    """The download script with a folder in the place of the public datasets."""
    collect = script("collect")
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
        archive.writestr("in/1.png", b"zipped")
        archive.writestr("in/2.png", b"not listed")
    with tarfile.open(tmp_path / "b.tar.gz", "w:gz") as archive:
        for name in ("1.jpg", "2.jpg", "3.png", "4.JPG"):
            member = tarfile.TarInfo(name)
            member.size = len(name)
            archive.addfile(member, BytesIO(name.encode()))
    pictures = {"image": [{"bytes": b"first", "path": "x"}, {"bytes": b"second", "path": "y"}],
                "other": [None, {"bytes": b"beside", "path": "z"}], "raw": [b"plain", None], "text": ["a", "b"]}
    pq.write_table(pa.table(pictures), tmp_path / "c.parquet", row_group_size=1)
    pq.write_table(pa.table({"images": [[{"bytes": b"third"}, {"bytes": b"fourth"}]]}), tmp_path / "e.parquet")
    (tmp_path / "d.jpg").write_bytes(b"alone")

    class Files:
        def __init__(self, token):
            assert token is False

        def open(self, path, block_size):
            return (tmp_path / path.removeprefix("datasets/some/pictures@abc/")).open("rb")

    def one_file(dataset, name, repo_type, revision, token, local_dir):
        assert (dataset, repo_type, revision, token) == ("some/pictures", "dataset", "abc", False)
        return str(tmp_path / name)

    monkeypatch.setattr(collect, "HfFileSystem", Files)
    monkeypatch.setattr(collect, "hf_hub_download", one_file)
    monkeypatch.setattr(collect.urllib.request, "urlopen",
                        lambda address, timeout: (tmp_path / address.removeprefix("https://some.where/")).open("rb"))
    return collect


@pytest.mark.parametrize("places, found", [
    (["some/pictures@abc/a.zip#in/1.png"], [b"zipped"]),
    (["https://some.where/b.tar.gz#2.jpg", "some/pictures@abc/b.tar.gz#3.png"], [b"2.jpg", b"3.png"]),
    (["some/pictures@abc/c.parquet#1", "some/pictures@abc/c.parquet#1/7"], [b"beside", b"second"]),
    (["some/pictures@abc/c.parquet#0"], [b"first", b"plain"]),
    (["some/pictures@abc/e.parquet#0"], [b"fourth", b"third"]),
    (["https://some.where/d.jpg", "some/pictures@abc/d.jpg"], [b"alone", b"alone"]),
])
def test_images_are_read_from_the_listed_places(public_files, places, found):
    images = list(public_files.payloads("any", pd.DataFrame({"part": places})))
    assert sorted(payload for _, payload in images) == found
    assert all(key == hashlib.sha256(payload).hexdigest()[:20] for key, payload in images)


def test_all_photos_of_the_phone_archive_are_offered(public_files, monkeypatch):
    monkeypatch.setattr(public_files, "PHONE_PHOTOS", "some/pictures@abc/b.tar.gz")
    images = public_files.payloads("spaq", pd.DataFrame({"part": ["", ""]}))
    assert [payload for _, payload in images] == [b"1.jpg", b"2.jpg", b"4.JPG"]


def test_stills_get_their_listed_names(public_files, monkeypatch):
    taken = types.SimpleNamespace(take_still=lambda path, name, number: (f"{path.name} {name} {number}".encode(), "", ""))
    monkeypatch.setitem(sys.modules, "stills", taken)
    parts = ["some/pictures@abc/in/v.mp4#0", "some/pictures@abc/w.mp4#0", "some/pictures@abc/in/v.mp4#1"]
    images = dict(public_files.payloads("videos", pd.DataFrame({"part": parts, "file": ["a.png", "b.jpg", "c.webp"]})))
    assert images == {"a": b"v.mp4 some/pictures/in/v.mp4 0", "b": b"w.mp4 some/pictures/w.mp4 0",
                      "c": b"v.mp4 some/pictures/in/v.mp4 1"}


def test_stills_are_pictures_of_a_random_moment(script, tmp_path):
    av = pytest.importorskip("av", reason="PyAV is only needed to take stills from videos")
    stills, path = script("stills"), tmp_path / "video.mp4"
    with av.open(str(path), "w") as output:
        video = output.add_stream("libx264", rate=24)
        video.cctx.width, video.cctx.height, video.cctx.pix_fmt = 320, 180, "yuv420p"
        for number in range(48):
            frame = np.full((180, 320, 3), 40 + 3 * number, np.uint8)
            output.mux(video.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        output.mux(video.encode())
    taken = [stills.take_still(path, "some/video.mp4", number) for number in range(12)]
    assert {how == "as in the video" for _, _, how in taken} == {True, False}
    for payload, ending, how in taken:
        with Image.open(BytesIO(payload)) as still:
            assert ending == {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[still.format]
            assert still.size == ((320, 180) if how == "as in the video" else tuple(map(int, how.split()[1].split("x"))))
            assert 40 < np.asarray(still.convert("L")).mean() < 190
    first = next(number for number, (_, _, how) in enumerate(taken) if how == "as in the video")
    assert stills.take_still(path, "some/video.mp4", first) == taken[first]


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
    ai, made = scored["label"] != "real", scored["group"] == "made"
    groups = {
        "All AI pictures": scored[ai],
        "All real photos and video stills": scored[~ai & ~made],
        "All other pictures made by people": scored[made],
    }
    columns = {"new": "score_new", "picture": "score_picture", "present": "score_26_december", "main": "score_main"}
    for name, images in groups.items():
        assert len(images) == results[name]["images"]
        for model, column in columns.items():
            right = (images[column] > 0.5) == (images["label"] != "real")
            assert round(100 * right.mean(), 1) == results[name][f"right_{model}"]

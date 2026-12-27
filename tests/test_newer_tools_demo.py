"""The demo-only profile for newer AI tools; generated images and made-up names only."""

from io import BytesIO
import json
import os
from pathlib import Path
import platform
import runpy

from fastapi.testclient import TestClient
import joblib
import numpy as np
from PIL import Image, PngImagePlugin
import pytest
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits
import yaml

from aidetect.evaluate import _model_library_versions
from aidetect.features import extract_frequency_features, feature_names
from aidetect.io_utils import config_hash, load_config, sha256_of_file
from aidetect.preprocess import PREPROCESS_VERSION, preprocess_image
from app.backend import demo, inference
from app.backend.demo import DEMO_NOTICE, DemoOnlyService, read_model_record
from app.backend.file_notes import note_weights, with_notes
from app.backend.patches import cut_patches, patch_grid, patch_positions
from scripts import run_demo

PROJECT = Path(__file__).parents[1]
PROFILE = "newer_tools"
CONFIG = run_demo.DEMO_ONLY_PROFILES[PROFILE]
SIDE = 32  # patch side in these tests
R0, K_MAD = 8, 3


def picture(width, height, seed=3):
    """An image that is smooth on the left and noisy on the right, so its patches differ."""
    noise = np.random.default_rng(seed).standard_normal((height, width, 3))
    smooth = gaussian_filter(noise, (4, 4, 0)) * 8
    share = np.linspace(0, 1, width)[None, :, None]
    return Image.fromarray(np.clip(128 + 40 * (smooth * (1 - share) + noise * share), 0, 255).astype(np.uint8))


def encoded(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def features(payload, cfg):
    return extract_frequency_features(preprocess_image(payload, cfg), cfg, R0, K_MAD)


def log_odds(classifier, rows):
    real, noisy = classifier.predict_proba(rows).T
    return np.log(noisy / real)


@pytest.fixture(scope="module")
def shared_model():
    """Small settings and a model in three parts that tells smooth pictures (0) from noisy ones (1)."""
    cfg = load_config(PROJECT / CONFIG)
    cfg.update(image_size=SIDE, rapsd_rings=8)
    cfg["frequency"]["block_spectrum"]["sizes"] = [8, 16]
    rows, noisy = [], []
    for seed in range(12):
        image = picture(320, SIDE, seed)
        for noise, lefts in enumerate([(0, 20, 40), (248, 268, 288)]):
            rows.append([features(encoded(image.crop((left, 0, left + SIDE, SIDE))), cfg) for left in lefts])
            noisy.append(noise)
    rows, noisy = np.array(rows), np.array(noisy)
    patch = make_pipeline(StandardScaler(), MLPClassifier((4,), solver="lbfgs", alpha=30, random_state=0))
    patch.fit(rows.reshape(-1, rows.shape[-1]), noisy.repeat(3))
    means_and_spreads = np.concatenate([rows.mean(1), rows.std(1)], axis=1)
    image = make_pipeline(StandardScaler(), MLPClassifier((4,), solver="lbfgs", alpha=30, random_state=0))
    image.fit(means_and_spreads, noisy)
    scores = [[log_odds(patch, own).mean(), whole] for own, whole in zip(rows, log_odds(image, means_and_spreads))]
    return cfg, {"patch": patch, "image": image, "vote": LogisticRegression(C=0.1).fit(scores, noisy)}


@pytest.fixture
def project(tmp_path, shared_model, monkeypatch):
    """A small project with this profile, its model and its record; the demo command uses it."""
    cfg, model = shared_model
    artifacts = tmp_path / cfg["paths"]["artifacts_root"]
    (artifacts / "models").mkdir(parents=True)
    (tmp_path / "app/backend").mkdir(parents=True)
    (tmp_path / "app/backend/settings.yaml").write_bytes((PROJECT / "app/backend/settings.yaml").read_bytes())
    (tmp_path / CONFIG).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    joblib.dump(model, artifacts / "models/frequency_model.joblib")
    write_record(tmp_path, cfg)
    monkeypatch.setattr(run_demo, "ROOT", tmp_path)
    return tmp_path


def write_record(root, cfg, **changes):
    artifacts = root / cfg["paths"]["artifacts_root"]
    record = {
        "artifact_key": "generated_model",
        "config_sha256": config_hash(cfg),
        "model_sha256": sha256_of_file(artifacts / "models/frequency_model.joblib"),
        "r0": R0,
        "k_mad": K_MAD,
        "versions": {"python": platform.python_version(), **_model_library_versions()},
        "learned_from": {"ai_images": 12, "ai_tools": ["Tool A", "Tool B", "Tool C"],
                         "real_photos": 12, "photo_sources": ["Photo set A"]},
        "limits": "It misses blurred images.",
        "large_image": None,
        **changes,
    }
    (artifacts / "model_record.json").write_text(json.dumps(record), encoding="utf-8")
    return record


def service_of(root):
    return DemoOnlyService(root, run_demo.demo_settings(PROFILE))


def patch_features(image, cfg):
    """Features at every listed position, from separately cut patches; equal patches are repeated."""
    rows = []
    for x, y in cfg["demo"]["patch_positions"]:
        left, top = (int(share * (length - SIDE)) // 16 * 16 for share, length in ((x, image.width), (y, image.height)))
        rows.append(features(encoded(image.crop((left, top, left + SIDE, top + SIDE))), cfg))
    return np.array(rows)


@pytest.mark.parametrize("size,prepared", [((32, 32), 1), ((32, 46), 2), ((32, 64), 2), ((160, 160), 5), ((165, 131), 6)])
def test_score_uses_all_listed_patches(project, shared_model, monkeypatch, size, prepared):
    cfg, model = shared_model
    image = picture(*size)
    calls = []
    monkeypatch.setattr(inference, "preprocess_image", lambda *args: calls.append(args) or preprocess_image(*args))
    result = service_of(project).analyze(encoded(image))
    rows = patch_features(image, cfg)
    assert len(rows) == 5 and len(calls) == prepared  # equal patches of a small image are prepared once
    scores = log_odds(model["patch"], rows)
    assert prepared < 5 or np.ptp(scores) > 0.1  # otherwise all patches could not be told from one
    whole = log_odds(model["image"], [[*rows.mean(0), *rows.std(0)]])[0]
    expected = model["vote"].predict_proba([[scores.mean(), whole]])[0, 1]
    assert result["ai_probability"] == pytest.approx(expected, abs=1e-4)  # the fast features round a little
    assert result["prediction"] == int(expected > 0.5)
    assert result["label"] == ("AI-generated" if result["prediction"] else "Real")
    # The page shows the spectrum of the centre patch, as for the research profiles.
    np.testing.assert_allclose(result["rapsd"]["log_power"], features(encoded(image), cfg)[2:10])


def test_notes_in_the_file_are_one_factor_and_missing_ones_change_nothing(project, shared_model):
    cfg, _ = shared_model
    service, image = service_of(project), picture(64, 64)
    text, camera = PngImagePlugin.PngInfo(), Image.Exif()
    text.add_text("parameters", "a fox\nSteps: 20, Sampler: Euler")
    camera.update({0x010F: "Apple", 0x0110: "iPhone 15"})
    camera.get_ifd(0x8769)[0x829A] = 0.01
    answers = {}
    for name, options in {"none": {}, "mark": {"pnginfo": text}, "camera": {"exif": camera}}.items():
        stream = BytesIO()
        image.save(stream, format="PNG", **options)
        answers[name] = service.analyze(stream.getvalue())
    alone = answers["none"]["ai_probability"]
    assert answers["none"]["file_notes"] == {"ai_mark": None, "camera": None}
    assert answers["mark"]["file_notes"]["ai_mark"] == "the settings of an AI image program"
    assert answers["camera"]["file_notes"]["camera"] == "Apple iPhone 15"
    for answer in answers.values():
        assert answer["picture_probability"] == pytest.approx(alone)
        assert answer["ai_probability"] == pytest.approx(
            with_notes(alone, answer["file_notes"], note_weights(cfg)))
        assert answer["prediction"] == int(answer["ai_probability"] > 0.5)
        assert answer["label"] == ("AI-generated" if answer["prediction"] else "Real")
    assert answers["camera"]["ai_probability"] < alone < answers["mark"]["ai_probability"]


def test_unusable_note_weights_leave_measurements_only(project, shared_model):
    cfg, _ = shared_model
    changed = {**cfg, "demo": {**cfg["demo"], "file_notes": {"ai_mark": 6}}}
    (project / CONFIG).write_text(yaml.safe_dump(changed), encoding="utf-8")
    write_record(project, changed)
    assert service_of(project).health()["ready"] is False
    without = {**cfg, "demo": {name: value for name, value in cfg["demo"].items() if name != "file_notes"}}
    (project / CONFIG).write_text(yaml.safe_dump(without), encoding="utf-8")
    write_record(project, without)
    result = service_of(project).analyze(encoded(picture(64, 64)))
    assert result["ai_probability"] is not None and "file_notes" not in result


def test_picture_and_model_are_read_once(project, shared_model, monkeypatch):
    decoded, checked, decode, check = [], [], PngImagePlugin.PngImageFile.load_end, demo.sha256_of_file
    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load_end", lambda image: decoded.append(image) or decode(image))
    monkeypatch.setattr(demo, "sha256_of_file", lambda path: checked.append(path) or check(path))
    service, payload = service_of(project), encoded(picture(165, 131))
    first, second = service.analyze(payload), service.analyze(payload)
    assert first == second and len(decoded) == 2 and len(checked) == 1
    model = project / shared_model[0]["paths"]["artifacts_root"] / "models/frequency_model.joblib"
    os.utime(model, ns=(1, 1))  # the file could be another one now
    assert service.health()["ready"] is True and len(checked) == 2


def test_networks_use_one_thread_and_give_the_others_back(project, monkeypatch):
    def threads():
        return [library["num_threads"] for library in threadpool_info() if library["user_api"] == "blas"]

    used, original = [], demo.image_probability
    monkeypatch.setattr(demo, "image_probability", lambda *parts: used.append(threads()) or original(*parts))
    with threadpool_limits(limits=2, user_api="blas"):
        before = threads()
        assert service_of(project).analyze(encoded(picture(80, 64)))["ai_probability"] is not None
        assert threads() == before
    assert used and all(count == 1 for count in used[0])


def test_rotated_photos_are_cut_after_turning_them_upright(project):
    image = picture(101, 67)
    exif = Image.Exif()
    exif[0x0112] = 6  # stored lying on its side
    stream = BytesIO()
    image.transpose(Image.Transpose.ROTATE_90).save(stream, format="PNG", exif=exif)
    service = service_of(project)
    turned, upright = service.analyze(stream.getvalue()), service.analyze(encoded(image))
    assert turned["ai_probability"] == upright["ai_probability"]


@pytest.mark.parametrize("name", [*(config for config, _ in run_demo.PROFILES.values()), "config.yaml"])
def test_research_profiles_keep_the_single_centre_patch(name):
    cfg = load_config(PROJECT / name)
    assert patch_positions(cfg) is None and note_weights(cfg) is None  # metadata is no factor in the research


@pytest.mark.parametrize("positions", [None, [], "centre", [0.5, 0.5], [[0.5]], [[0.5, 1.1]], [[0.5, "0.5"]],
                                       [[0.5, float("nan")]], [[True, 0.5]]])
def test_unusable_positions_are_refused(positions):
    cfg = {**load_config(PROJECT / CONFIG), "demo": {"patch_positions": positions}}
    with pytest.raises(ValueError, match="patch_positions must list pairs"):
        patch_positions(cfg)


def test_patches_start_on_the_blocks_of_compressed_files():
    """A photo with an odd size and an AI image with an even one must not differ in this."""
    image = picture(300, 201)
    counts, patches = cut_patches(encoded(image), [(0.5, 0.5), (0.25, 0.75), (1, 1)], SIDE, 16)
    places = [(134, 84), (128, 80), (64, 112), (256, 160)]
    assert counts == [0, 1, 1, 1]  # the plain centre patch does not start on a block, so it does not count
    for (left, top), patch in zip(places, patches, strict=True):
        with Image.open(BytesIO(patch)) as cut:
            assert np.array_equal(np.asarray(cut), np.asarray(image.crop((left, top, left + SIDE, top + SIDE))))


@pytest.mark.parametrize("mode", ["RGB", "L", "P", "RGBA", "CMYK"])
def test_patches_have_the_colours_of_the_whole_picture(mode):
    image = picture(300, 201).convert(mode)
    stream = BytesIO()
    image.save(stream, format="JPEG" if mode == "CMYK" else "PNG")
    with Image.open(stream) as stored:
        whole = np.asarray(stored.convert("RGB"))
    _, (centre, _) = cut_patches(stream.getvalue(), [(0, 0)], SIDE)
    with Image.open(BytesIO(centre)) as cut:
        assert np.array_equal(np.asarray(cut), whole[84:84 + SIDE, 134:134 + SIDE])


def test_damaged_and_small_files_are_image_errors():
    payload = encoded(picture(64, 64))
    for damaged in (b"no picture", payload[:200], payload[:60] + b"\0" * 40 + payload[100:]):
        with pytest.raises(ValueError, match="Unable to decode image"):
            cut_patches(damaged, [(0.5, 0.5)], SIDE)
    with pytest.raises(ValueError, match="smaller than target"):
        cut_patches(encoded(picture(64, SIDE - 1)), [(0.5, 0.5)], SIDE)


@pytest.mark.parametrize("grid", [0, -16, 1.5, "16", True])
def test_unusable_grid_is_refused(grid):
    cfg = load_config(PROJECT / CONFIG)
    with pytest.raises(ValueError, match="patch_grid must be a positive whole number"):
        patch_grid({**cfg, "demo": {**cfg["demo"], "patch_grid": grid}})


def test_positions_need_preprocessing_that_cuts_instead_of_shrinking():
    cfg = {**load_config(PROJECT / CONFIG), "preprocess": PREPROCESS_VERSION}
    with pytest.raises(ValueError, match="fixed-patch preprocessing"):
        patch_positions(cfg)


def test_page_describes_the_model_from_its_record(project, shared_model):
    record = write_record(project, shared_model[0], limits="It misses small images.")
    client = TestClient(run_demo.build_demo_app(profile=PROFILE))
    health = client.get("/api/health").json()
    result = client.post("/api/analyze", content=encoded(picture(64, 64))).json()
    assert health["ready"] is True and health["warnings"] == []
    assert health["learned_from"] == record["learned_from"]
    assert health["limits"] == "It misses small images."
    assert result["model"] == "generated_model"
    for response in (health, result):
        assert response["disclaimer"] == (
            "Model score for images from 3 AI tools; not proof of authenticity; may be wrong on other generators, "
            "screenshots or compressed images. Analysis uses 5 uniformly encoded fixed patches.")
        assert response["demo_mode"] is True and response["research_authorized"] is False
        assert response["demo_notice"] == DEMO_NOTICE


def test_large_image_limit_comes_from_the_record(project, shared_model):
    payload = encoded(picture(1100, 40))  # larger than the limit of the research profiles
    assert service_of(project).analyze(payload)["caution"] is None
    write_record(project, shared_model[0], large_image={"side": 1099, "caution": "Too large to be sure."})
    service = service_of(project)
    assert service.analyze(payload)["caution"] == "Too large to be sure."
    assert service.analyze(encoded(picture(1099, 40)))["caution"] is None


def test_changed_model_or_settings_leave_measurements_only(project, shared_model):
    cfg, _ = shared_model
    service, payload = service_of(project), encoded(picture(64, 64))
    assert service.health()["ready"] is True
    settings = (project / CONFIG).read_text(encoding="utf-8")
    (project / CONFIG).write_text(yaml.safe_dump({**cfg, "seed": 1}), encoding="utf-8")
    assert service.health()["ready"] is False
    (project / CONFIG).write_text(settings, encoding="utf-8")
    assert service.health()["ready"] is True
    (project / cfg["paths"]["artifacts_root"] / "models/frequency_model.joblib").write_bytes(b"another model")
    assert service.health()["ready"] is False
    result = service.analyze(payload)
    assert result["mode"] == "feature_analysis" and result["prediction"] is None
    assert result["demo_notice"] == DEMO_NOTICE


@pytest.mark.parametrize("change", ["other features", "missing part", "not in parts"])
def test_unfitting_model_is_not_served(project, shared_model, change):
    cfg, model = shared_model
    narrow = LogisticRegression().fit(np.eye(4, len(feature_names(cfg)) - 1), [0, 1, 0, 1])
    other = {"other features": {**model, "patch": narrow}, "not in parts": model["patch"],
             "missing part": {name: part for name, part in model.items() if name != "vote"}}[change]
    joblib.dump(other, project / cfg["paths"]["artifacts_root"] / "models/frequency_model.joblib")
    write_record(project, cfg)
    assert service_of(project).health()["ready"] is False


@pytest.mark.parametrize("changes,message", [
    ({"config_sha256": "0" * 64}, "not made with the settings"),
    ({"model_sha256": None}, "unusable fields: model_sha256"),
    ({"limits": " "}, "unusable fields: limits"),
    ({"large_image": {"side": 1024}}, "unusable fields: large_image"),
    ({"learned_from": None}, "ai_images, learned_from.ai_tools, learned_from.real_photos, learned_from.photo_sources"),
    ({"learned_from": {"ai_images": 1, "ai_tools": ["Tool A", "Tool A"], "real_photos": 1,
                       "photo_sources": ["Photo set A"]}}, "unusable fields: learned_from.ai_tools$"),
])
def test_unusable_record_stops_the_start(project, shared_model, changes, message):
    write_record(project, shared_model[0], **changes)
    with pytest.raises(ValueError, match=message):
        run_demo.build_demo_app(profile=PROFILE)


def test_start_command_accepts_the_profile_and_explains_a_missing_model(project, shared_model, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(run_demo.uvicorn, "run", lambda app, **options: started.append(TestClient(app)))
    monkeypatch.setattr("sys.argv", ["run_demo.py", "--profile", PROFILE])
    run_demo.main()
    assert capsys.readouterr().out == ""
    assert started[0].get("/api/health").json()["ready"] is True
    model = project / shared_model[0]["paths"]["artifacts_root"] / "models/frequency_model.joblib"
    model.unlink()
    run_demo.main()
    assert f"No model file at {model}" in capsys.readouterr().out
    assert started[1].get("/api/health").json()["ready"] is False


@pytest.mark.parametrize("script", ["freeze.py", "evaluate_test.py"])
def test_freeze_and_test_evaluation_refuse_the_profile(monkeypatch, script):
    main = runpy.run_path(str(PROJECT / "scripts" / script))["main"]
    monkeypatch.setattr("sys.argv", [script, "--config", CONFIG])
    with pytest.raises(ValueError, match="demo-only profile"):
        main()


def test_shipped_profile_uses_the_research_preprocessing_and_features():
    demo, research = load_config(PROJECT / CONFIG), load_config(PROJECT / "config_r2_blocks.yaml")
    for name in ("image_size", "rapsd_rings", "preprocess", "frequency"):
        assert demo[name] == research[name]
    assert patch_positions(demo) == [(0.5, 0.5), (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)]
    assert patch_grid(demo) == 16 and patch_grid(research) == 1
    assert note_weights(demo) == {"ai_mark": 6.0, "camera": -3.0}
    assert demo["paths"]["artifacts_root"] not in {
        load_config(PROJECT / config)["paths"]["artifacts_root"] for config, _ in run_demo.PROFILES.values()}
    assert run_demo.DEFAULT_PROFILE in run_demo.PROFILES


def test_shipped_record_and_model_serve_the_demo():
    artifacts = PROJECT / load_config(PROJECT / CONFIG)["paths"]["artifacts_root"]
    if not (artifacts / "model_record.json").is_file():
        pytest.skip("no model for newer AI tools has been trained yet")
    record = read_model_record(PROJECT, CONFIG)
    model = artifacts / "models/frequency_model.joblib"
    if not model.is_file():
        pytest.skip(f"{model.relative_to(PROJECT).as_posix()} is not in Git; copy it there to check it")
    service = DemoOnlyService(PROJECT, run_demo.demo_settings(PROFILE))
    assert service.health()["ready"] is True
    assert service.analyze(encoded(picture(256, 256)))["model"] == record["artifact_key"]

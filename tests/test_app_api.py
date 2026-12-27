"""Phase 8 upload, artifact gates, and parity; synthetic artifacts only."""

from io import BytesIO
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import zlib

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from sklearn.dummy import DummyClassifier
import yaml

from aidetect.evaluate import _model_library_versions, _positive_probabilities
from aidetect.feature_extraction import _row_from_summary, summarize_preprocessed_image
from aidetect.features import extract_frequency_features, feature_names, power_spectrum, rapsd, spectral_entropy
from aidetect.io_utils import config_hash, load_config, sha256_of_file
from aidetect.preprocess import preprocess_image
from aidetect.train import make_frequency_matrix
from app.backend import demo
from app.backend.demo import DEMO_NOTICE, DevelopmentDemoService
from app.backend.inference import LARGE_IMAGE_CAUTION, InferenceService
from app.backend.main import create_app
from scripts import run_demo

PROJECT = Path(__file__).parents[1]
R2_ARTIFACTS = "artifacts/r2_fast_rf_t4"
TRAINED_WITH = {"python": platform.python_version(), **_model_library_versions()}  # as training records it


@pytest.fixture
def bundle(tmp_path):
    cfg = load_config("config.yaml")
    cfg.update(image_size=32, rapsd_rings=8)
    cfg["paths"]["artifacts_root"] = "artifacts"
    root = tmp_path / "project"
    artifacts = root / "artifacts"
    (artifacts / "models").mkdir(parents=True)
    (root / "src/aidetect").mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for name in ("preprocess.py", "features.py", "evaluate.py"):
        (root / "src/aidetect" / name).write_bytes((Path("src/aidetect") / name).read_bytes())
    record = {"config_sha256": config_hash(cfg), "splits_sha256": "synthetic-split"}
    primary = {**record, "feature_set": "frequency", "model": "rf", "artifact_key": "frequency_rf",
               "selection_metric": "validation_accuracy"}
    choice = {**record, "r0": 8, "k_mad": 3}
    for name, value in (("primary_model", primary), ("feature_choice", choice), ("versions", TRAINED_WITH)):
        (artifacts / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    model = DummyClassifier(strategy="prior").fit(np.zeros((4, 12)), [0, 1, 1, 1])
    joblib.dump(model, artifacts / "models/frequency_rf.joblib")
    files = [root / "config.yaml", *artifacts.glob("*.json"), *artifacts.glob("models/*"), *root.glob("src/aidetect/*")]
    lock = {"schema_version": 1, "config_sha256": config_hash(cfg), "primary_model": "frequency_rf",
            "splits_sha256": "synthetic-split", "hashes": {p.relative_to(root).as_posix(): sha256_of_file(p) for p in files}}
    (artifacts / "FREEZE.lock").write_text(json.dumps(lock), encoding="utf-8")
    settings = load_config("app/backend/settings.yaml")
    settings["research_config"] = "config.yaml"
    settings["max_upload_bytes"] = 50000
    stream = BytesIO()
    Image.fromarray(np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(stream, format="PNG")
    service = InferenceService(root, settings)
    return root, cfg, settings, service, stream.getvalue()


def test_api_probability_and_features_match_evaluation_path(bundle):
    root, cfg, settings, service, payload = bundle
    before = {p.relative_to(root): sha256_of_file(p) for p in root.rglob("*") if p.is_file()}
    client = TestClient(create_app(root, service=service, settings=settings))
    response = client.post("/api/analyze", content=payload, headers={"content-type": "image/png"})
    assert response.status_code == 200
    result = response.json()
    x = preprocess_image(payload, cfg)
    summary = summarize_preprocessed_image(x, cfg)
    row = _row_from_summary({"id": "synthetic", "label": 1, "group_id": "g", "split": "test", "rel_path": "unused"}, summary, cfg["extraction"]["peak_k_mad"])
    matrix, _ = make_frequency_matrix(pd.DataFrame([row]), cfg, r0=8, k_mad=3)
    np.testing.assert_allclose(matrix[0], extract_frequency_features(x, cfg, 8, 3), rtol=1e-12)
    model = joblib.load(root / "artifacts/models/frequency_rf.joblib")
    pred, prob = _positive_probabilities(model, matrix, "frequency_rf")
    assert result["prediction"] == int(pred[0])
    assert result["ai_probability"] == float(prob[0]) == .75
    assert result["label"] == "AI-generated" and len(result["rapsd"]["log_power"]) == 8
    assert result["spectrum_png"].startswith("data:image/png;base64,")
    assert before == {p.relative_to(root): sha256_of_file(p) for p in root.rglob("*") if p.is_file()}
    assert not (root / "artifacts/EVALUATION_STARTED.json").exists()


def test_only_large_images_carry_a_caution(bundle):
    root, _, settings, service, payload = bundle  # the image is 64 x 64
    client = TestClient(create_app(root, service=service, settings=settings))
    for largest_side_without_caution, caution in ((64, None), (63, LARGE_IMAGE_CAUTION)):
        settings["large_image_side"] = largest_side_without_caution
        assert client.post("/api/analyze", content=payload).json()["caution"] == caution


@pytest.fixture
def r2_project(tmp_path):
    """The committed R2 config and selection records with a generated stand-in model.

    The reviewed model is kept out of Git, so these tests must not need it.
    """
    root = tmp_path / "r2-serving"
    for relative in ("config_r2_fast_rf_t4.yaml", *(f"{R2_ARTIFACTS}/{name}.json"
                     for name in ("feature_choice", "primary_model", "versions")),
                     *(f"src/aidetect/{name}.py" for name in ("preprocess", "features", "evaluate"))):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT / relative, destination)
    width = len(feature_names(load_config(root / "config_r2_fast_rf_t4.yaml")))
    model = DummyClassifier(strategy="prior").fit(np.zeros((4, width)), [0, 1, 1, 1])
    model_path = root / R2_ARTIFACTS / "models/frequency_svm.joblib"
    model_path.parent.mkdir()
    joblib.dump(model, model_path)
    stream = BytesIO()
    Image.fromarray(np.random.default_rng(7).integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(
        stream, format="PNG")
    return root, model_path, stream.getvalue()


def demo_settings(model_sha256):
    return {**load_config(PROJECT / "app/backend/settings.yaml"), "demo_mode": True,
            "demo_model_path": f"{R2_ARTIFACTS}/models/frequency_svm.joblib",
            "demo_model_sha256": model_sha256}


def test_r2_serving_contract_with_generated_model(r2_project):
    root, _, payload = r2_project
    artifacts = root / R2_ARTIFACTS
    config = load_config(root / "config_r2_fast_rf_t4.yaml")
    primary = json.loads((artifacts / "primary_model.json").read_text())
    choice = json.loads((artifacts / "feature_choice.json").read_text())
    assert config_hash(config) == primary["config_sha256"]
    assert primary["artifact_key"] == "frequency_svm"
    assert (choice["r0"], choice["k_mad"]) == (120, 5)
    assert config["preprocess"]["version"] == 2
    assert config["preprocess"]["crop"] == "fixed_center_patch"
    assert len(feature_names(config)) == 68

    required = [path for path in root.rglob("*") if path.is_file()]
    lock = {
        "schema_version": 1,
        "config_sha256": config_hash(config),
        "primary_model": "frequency_svm",
        "splits_sha256": primary["splits_sha256"],
        "hashes": {path.relative_to(root).as_posix(): sha256_of_file(path) for path in required},
    }
    (artifacts / "FREEZE.lock").write_text(json.dumps(lock), encoding="utf-8")

    settings = load_config(PROJECT / "app/backend/settings.yaml")
    service = InferenceService(root, settings)
    response = TestClient(create_app(root, service=service, settings=settings)).post(
        "/api/analyze", content=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "frequency_svm"
    assert body["processed_size"] == 256
    assert (body["prediction"], body["ai_probability"]) == (1, 0.75)
    assert len(body["rapsd"]["log_power"]) == 64
    assert (body["rapsd"]["radius"][0], body["rapsd"]["radius"][-1]) == (2.0, 128.0)


def test_demo_reads_its_files_again_only_after_a_change(r2_project, monkeypatch):
    root, model_path, payload = r2_project
    checked, check = [], demo.sha256_of_file
    monkeypatch.setattr(demo, "sha256_of_file", lambda path: checked.append(path) or check(path))
    service = DevelopmentDemoService(root, demo_settings(sha256_of_file(model_path)))
    first, second = service.analyze(payload), service.analyze(payload)
    assert first == second and checked == [model_path]
    records = [root / R2_ARTIFACTS / f"{name}.json" for name in ("feature_choice", "primary_model", "versions")]
    for count, path in enumerate([root / "config_r2_fast_rf_t4.yaml", model_path, *records], start=2):
        os.utime(path, ns=(1, 1))  # the file could be another one now
        assert service.analyze(payload) == first and len(checked) == count
    choice = json.loads(records[0].read_text())
    records[0].write_text(json.dumps({**choice, "config_sha256": "another configuration"}))
    assert service.analyze(payload)["ai_probability"] is None and service.health()["ready"] is False
    records[0].write_text(json.dumps(choice))
    assert service.analyze(payload) == first


@pytest.mark.parametrize("name", TRAINED_WITH)
def test_another_library_version_warns_but_another_python_does_not(r2_project, name):
    root, model_path, payload = r2_project
    (root / R2_ARTIFACTS / "versions.json").write_text(json.dumps({**TRAINED_WITH, name: "0.0.1"}))
    service = DevelopmentDemoService(root, demo_settings(sha256_of_file(model_path)))
    expected = [] if name == "python" else [f"{name}: trained with 0.0.1, installed {TRAINED_WITH[name]}"]
    assert service.health()["warnings"] == service.analyze(payload)["warnings"] == expected


def test_demo_serves_without_a_lock_and_labels_every_response(r2_project):
    root, model_path, payload = r2_project
    settings = demo_settings(sha256_of_file(model_path))
    service = DevelopmentDemoService(root, settings)
    client = TestClient(create_app(root, service=service, settings=settings))
    label = {"demo_mode": True, "research_authorized": False, "demo_notice": DEMO_NOTICE}

    health = client.get("/api/health").json()
    assert health["ready"] is True
    predicted = client.post("/api/analyze", content=payload).json()
    assert predicted["ai_probability"] == 0.75
    for response in (health, predicted):
        assert response["mode"] == "development_demo"
        assert label.items() <= response.items()
    assert not (root / R2_ARTIFACTS / "FREEZE.lock").exists()

    model_path.write_bytes(b"changed model")
    assert client.get("/api/health").json()["ready"] is False
    features_only = client.post("/api/analyze", content=payload).json()
    assert features_only["mode"] == "feature_analysis" and features_only["prediction"] is None
    assert label.items() <= features_only.items()


@pytest.mark.parametrize("profile", run_demo.PROFILES)
def test_trained_model_matches_its_recorded_hash_and_serves_the_demo(r2_project, profile):
    _, _, payload = r2_project
    settings = run_demo.demo_settings(profile)
    if not (PROJECT / settings["demo_model_path"]).is_file():
        pytest.skip(f"{settings['demo_model_path']} is not in Git; copy it there to check it")
    service = DevelopmentDemoService(PROJECT, settings)
    assert service.health()["ready"] is True
    result = service.analyze(payload)
    assert result["mode"] == "development_demo" and result["prediction"] in (0, 1)
    assert 0.0 <= result["ai_probability"] <= 1.0


@pytest.mark.parametrize("profile", run_demo.PROFILES)
def test_demo_profiles_select_matching_config_model_and_records(profile):
    settings = run_demo.demo_settings(profile)
    config = load_config(PROJECT / settings["research_config"])
    artifacts = Path(config["paths"]["artifacts_root"])
    assert Path(settings["demo_model_path"]) == artifacts / "models/frequency_svm.joblib"
    primary = json.loads((PROJECT / artifacts / "primary_model.json").read_text())
    assert (primary["artifact_key"], primary["config_sha256"]) == ("frequency_svm", config_hash(config))
    manifest = json.loads((PROJECT / run_demo.PROFILES[profile][1]).read_text())
    for name in ("feature_choice", "primary_model", "versions", "training_results"):
        # The recorded hashes are of the files with Unix line endings, as Git stores them.
        assert manifest[f"artifacts/{name}.json"] == sha256_of_file(PROJECT / artifacts / f"{name}.json")


def test_demo_launcher_explains_a_missing_model_and_still_starts(monkeypatch, capsys, tmp_path):
    started = {}
    monkeypatch.setattr(run_demo.uvicorn, "run", lambda app, **options: started.update(options))
    monkeypatch.setattr(run_demo, "ROOT", tmp_path)
    monkeypatch.setattr(run_demo, "build_demo_app", lambda **options: started.update(options))
    monkeypatch.setattr(run_demo, "demo_settings", lambda profile: {"demo_model_path": f"{profile}.joblib"})
    monkeypatch.setattr("sys.argv", ["run_demo.py", "--port", "8001", "--profile", "r2_fast_rf_t4"])
    run_demo.main()
    assert started == {"lan_host": "127.0.0.1", "profile": "r2_fast_rf_t4", "host": "127.0.0.1", "port": 8001}
    assert f"No model file at {tmp_path / 'r2_fast_rf_t4.joblib'}" in capsys.readouterr().out
    (tmp_path / "r2_fast_rf_t4.joblib").write_bytes(b"model")
    run_demo.main()
    assert capsys.readouterr().out == ""


def test_only_this_computer_or_the_named_network_address_is_served(bundle):
    root, _, settings, service, _ = bundle

    def status(host, **options):
        api = create_app(root, service=service, settings=settings, **options)
        return TestClient(api, base_url=f"http://{host}:8000").get("/api/health").status_code

    assert status("127.0.0.1") == 200
    assert status("192.168.1.20") == 400
    assert status("192.168.1.20", lan_host="192.168.1.20") == 200
    assert status("elsewhere.example", lan_host="192.168.1.20") == 400


def test_rapsd_axis_is_the_middle_of_each_measured_ring(bundle):
    root, _, settings, service, payload = bundle
    client = TestClient(create_app(root, service=service, settings=settings))
    expected = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    assert client.post("/api/analyze", content=payload).json()["rapsd"]["radius"] == expected
    (root / "artifacts/FREEZE.lock").unlink()
    without_model = client.post("/api/analyze", content=payload).json()
    assert without_model["mode"] == "feature_analysis"
    assert without_model["rapsd"]["radius"] == expected


@pytest.mark.parametrize("payload,code", [(b"not a picture.jpg", 422), (b"", 422), (b"a" * 50001, 413)], ids=["corrupt", "empty", "too-large"])
def test_bad_uploads_return_clear_errors(bundle, payload, code):
    root, _, settings, service, _ = bundle
    response = TestClient(create_app(root, service=service, settings=settings)).post("/api/analyze", content=payload)
    assert response.status_code == code and isinstance(response.json()["detail"], str)


def test_small_and_unsupported_images(bundle):
    root, _, settings, service, _ = bundle
    client = TestClient(create_app(root, service=service, settings=settings))
    for format_name, size in (("PNG", 16), ("GIF", 64)):
        stream = BytesIO()
        Image.new("RGB", (size, size)).save(stream, format=format_name)
        response = client.post("/api/analyze", content=stream.getvalue())
        assert response.status_code == 422


def test_sixteen_bit_greyscale_is_refused_instead_of_analyzed_as_white(bundle):
    root, _, settings, service, _ = bundle
    gradient = np.linspace(0, 65535, 64 * 64).reshape(64, 64).astype(np.uint16)
    stream = BytesIO()
    Image.fromarray(gradient).save(stream, format="PNG")
    response = TestClient(create_app(root, service=service, settings=settings)).post(
        "/api/analyze", content=stream.getvalue())
    assert response.status_code == 422
    assert "16-bit" in response.json()["detail"]


def png_with_damaged_chunk(payload):
    """Split a PNG's image data in two and break the second chunk's name."""

    def chunk(name, body):
        return len(body).to_bytes(4, "big") + name + body + zlib.crc32(name + body).to_bytes(4, "big")

    start = payload.index(b"IDAT") - 4
    end = start + 12 + int.from_bytes(payload[start:start + 4], "big")
    data = payload[start + 8:end - 4]
    half = len(data) // 2
    return payload[:start] + chunk(b"IDAT", data[:half]) + chunk(b"\0DAT", data[half:]) + payload[end:]


@pytest.mark.parametrize("with_model", [True, False], ids=["model", "features-only"])
def test_damaged_png_is_an_image_error_not_a_model_error(bundle, with_model):
    root, _, settings, service, payload = bundle
    if not with_model:
        (root / "artifacts/FREEZE.lock").unlink()
    damaged = png_with_damaged_chunk(payload)
    with pytest.raises(SyntaxError):  # Pillow's own error for this damage
        Image.open(BytesIO(damaged)).load()
    response = TestClient(create_app(root, service=service, settings=settings)).post(
        "/api/analyze", content=damaged)
    assert response.status_code == 422
    assert "corrupt" in response.json()["detail"]


@pytest.mark.parametrize("error", [struct.error("not an integer"), TypeError("bad operand type")],
                         ids=["struct", "type"])
def test_damaged_photo_metadata_is_an_image_error(bundle, monkeypatch, error):
    root, _, settings, service, payload = bundle

    def damaged(*args):
        raise error

    monkeypatch.setattr("app.backend.inference.preprocess_image", damaged)
    response = TestClient(create_app(root, service=service, settings=settings)).post(
        "/api/analyze", content=payload)
    assert response.status_code == 422
    assert "corrupt" in response.json()["detail"]


def test_missing_or_changed_model_and_inputs_fail_closed(bundle):
    root, _, settings, service, payload = bundle
    client = TestClient(create_app(root, service=service, settings=settings))
    assert client.get("/api/health").json()["feature_analysis_available"] is True
    model_path = root / "artifacts/models/frequency_rf.joblib"
    model_path.unlink()
    health = client.get("/api/health").json()
    assert health["ready"] is False and health["feature_analysis_available"] is True
    model_path.write_bytes(b"changed model")
    health = client.get("/api/health").json()
    assert health["ready"] is False and health["feature_analysis_available"] is True
    response = client.post("/api/analyze", content=payload)
    assert response.status_code == 200
    result = response.json()
    assert result["mode"] == "feature_analysis"
    assert result["model_available"] is False
    assert result["prediction"] is None and result["ai_probability"] is None
    assert result["label"] is None and result["model"] is None
    assert result["feature_analysis"]["rapsd_ring_count"] == 8
    (root / "artifacts/FREEZE.lock").unlink()
    assert service.health()["ready"] is False


def test_feature_analysis_matches_shared_frequency_functions_without_model(bundle):
    root, cfg, settings, service, payload = bundle
    (root / "artifacts/FREEZE.lock").unlink()
    response = TestClient(create_app(root, service=service, settings=settings)).post(
        "/api/analyze", content=payload
    )
    assert response.status_code == 200
    result = response.json()
    image = preprocess_image(payload, cfg)
    power = power_spectrum(image, window=cfg["frequency"]["hann_window"])
    expected_entropy = spectral_entropy(power, epsilon=cfg["frequency"]["epsilon"])
    expected_rapsd = rapsd(power, cfg["rapsd_rings"], epsilon=cfg["frequency"]["epsilon"])
    assert result["feature_analysis"]["spectral_entropy"] == pytest.approx(expected_entropy)
    np.testing.assert_allclose(result["rapsd"]["log_power"], expected_rapsd)
    assert result["spectrum_png"].startswith("data:image/png;base64,")


def test_version_mismatch_warns_and_selected_model_is_required(bundle):
    root, _, _, service, _ = bundle
    version_file = root / "artifacts/versions.json"
    version_file.write_text(json.dumps({**TRAINED_WITH, "numpy": "old-version"}))
    lock_file = root / "artifacts/FREEZE.lock"
    lock = json.loads(lock_file.read_text())
    lock["hashes"]["artifacts/versions.json"] = sha256_of_file(version_file)
    lock_file.write_text(json.dumps(lock))
    health = service.health()
    assert health["ready"] and any("old-version" in text for text in health["warnings"])
    primary_file = root / "artifacts/primary_model.json"
    primary = json.loads(primary_file.read_text())
    primary["selection_metric"] = "test_accuracy"
    primary_file.write_text(json.dumps(primary))
    assert not service.health()["ready"]


def test_inference_runtime_error_is_a_clear_service_error(bundle, monkeypatch):
    root, _, settings, service, payload = bundle

    def failed_inference(_payload):
        raise RuntimeError("Internal model compatibility failure")

    monkeypatch.setattr(service, "analyze", failed_inference)
    client = TestClient(create_app(root, service=service, settings=settings))
    response = client.post("/api/analyze", content=payload)
    assert response.status_code == 503
    assert "model" in response.json()["detail"].lower()
    assert "Internal model" not in response.json()["detail"]

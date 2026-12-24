"""The block-spectrum profile from generated files to training, freeze, evaluation and app.

As in the real data, real photos are JPEG files and AI images are PNG files. No
downloads, real model, real test rows or project evaluation artifacts are used.
"""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import shutil
import subprocess

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq
import pytest
from scipy.ndimage import gaussian_filter
import yaml

import aidetect.train as train_module
from aidetect.evaluate import evaluate_test_once
from aidetect.features import feature_names
from aidetect.freeze import _validate_sealed_batch_metadata, freeze_phase7
from aidetect.io_utils import config_hash, load_config, sha256_of_file
from aidetect.preprocess import _canonical_patch
from aidetect.resaved_copies import COPY_SETS
from aidetect.train import _repeat_folds, _resaved_check, load_training_copies, load_training_features, run_phase6
from app.backend.inference import InferenceService

PROJECT = Path(__file__).parents[1]
CONFIG = "config_r2_blocks.yaml"
ROWS = {"train": 16, "val": 8, "test": 8}  # images per class


def _small_config(repo):
    cfg = load_config(PROJECT / CONFIG)
    cfg.update(image_size=32, rapsd_rings=8, pixel_baseline_size=8, cv_folds=2, search_iters=2, batch_size=20)
    cfg["frequency"]["block_spectrum"]["sizes"] = [8, 16]
    cfg["extraction"]["peak_k_mad"] = [3]
    training = cfg["training"]
    training["r0"] = {"min": 8, "max": 8, "step": 8}
    training["search_n_jobs"] = 1
    training["search_space"]["svm"] = {"C_loguniform": [1.0, 10.0], "gamma_loguniform": [0.001, 0.01]}
    training["search_space"]["rf"].update(n_estimators=[8, 10], min_samples_leaf=[1, 2], max_depth=[None, 3])
    training["search_space"]["xgb"].update(n_estimators=[8, 10], max_depth=[2, 3])
    cfg["paths"].update(data_root=str(repo / "data"), features_root=str(repo / "features"))
    return cfg


def _write_images(repo, cfg):
    """Blurred JPEG "photos" and noisy PNG "AI images", with the audit and split records."""
    data, artifacts = repo / "data", repo / cfg["paths"]["artifacts_root"]
    (data / "main").mkdir(parents=True)
    (data / "audit").mkdir()
    artifacts.mkdir(parents=True)
    rng, rows = np.random.default_rng(43), []
    for split, count in ROWS.items():
        for label in (0, 1):
            for index in range(count):
                name = f"{split}-{label}-{index:02d}"
                pixels = rng.integers(0, 256, (48, 60, 3)).astype(float)
                if label == 0:
                    pixels = gaussian_filter(pixels, sigma=(0.6, 0.6, 0))
                path = data / "main" / (name + (".png" if label else ".jpg"))
                options = {} if label else {"quality": (96, 80)[index % 2], "subsampling": 0}
                Image.fromarray(pixels.astype(np.uint8)).save(path, **options)
                payload = path.read_bytes()
                rows.append({"id": name, "label": label, "split": split, "group_id": f"g-{name}",
                             "rel_path": f"main/{path.name}", "sha256": sha256(payload).hexdigest(),
                             "canonical_sha256": sha256(_canonical_patch(payload, cfg)).hexdigest()})
    frame = pd.DataFrame(rows)
    frame[["id", "label", "split", "group_id"]].to_csv(data / "splits.csv", index=False, lineterminator="\n")
    frame.drop(columns="split").to_csv(data / "audit/active_manifest.csv", index=False, lineterminator="\n")
    active = sha256_of_file(data / "audit/active_manifest.csv")
    (data / "audit/audit_result.json").write_text(json.dumps(
        {"status": "passed", "protocol": "R2", "active_manifest_sha256": active}))
    digest = sha256_of_file(data / "splits.csv")
    (artifacts / "splits.sha256").write_text(digest + "\n")
    (artifacts / "splits.json").write_text(json.dumps({"splits_sha256": digest, "active_manifest_sha256": active}))
    return frame


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Extract every split with the real command and train once."""
    repo = tmp_path_factory.mktemp("blocks") / "repo"
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(PROJECT / "src/aidetect", repo / "src/aidetect", ignore=ignore)
    shutil.copytree(PROJECT / "scripts", repo / "scripts", ignore=ignore)
    (repo / ".gitignore").write_text("data/\nfeatures/\ncheckpoints/\nartifacts/r2_blocks/models/\n__pycache__/\n")
    cfg = _small_config(repo)
    (repo / CONFIG).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    rows = _write_images(repo, cfg)
    extract = runpy.run_path(str(repo / "scripts/extract_features.py"))["main"]
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(repo)
        for split in ROWS:
            patch.setattr("sys.argv", ["extract_features.py", "--config", CONFIG, "--split", split])
            extract()
        result = run_phase6(cfg, config_file=CONFIG, checkpoint_dir=repo / "checkpoints")
    return repo, cfg, rows, result


def test_copies_exist_for_training_and_validation_only(trained):
    repo, cfg, rows, _ = trained
    assert {path.name for path in (repo / "features").iterdir()} == {"train", "val", "test_sealed", *COPY_SETS}
    for name in COPY_SETS:
        stored = pd.concat(map(pd.read_parquet, sorted((repo / "features" / name).glob("*.parquet"))))
        assert set(stored["id"]) == set(rows.loc[rows["split"].eq(name.split("_")[0]), "id"])
        assert stored["label"].value_counts().nunique() == 1  # as many copies of each class


def test_training_learns_from_copies_but_selects_on_originals(trained):
    repo, cfg, _, result = trained
    images = 2 * ROWS["train"]
    assert (result["train_rows"], result["fitted_rows_with_copies"]) == (images, 3 * images)
    assert result["test_features_read"] is False
    assert set(result["feature_batches"]) == {"train", "val", *COPY_SETS}
    assert {(r["feature_set"], r["feature_count"]) for r in result["models"]} == {
        ("frequency", 12 + 2 * (25 + 81)), ("pixel", 64)}
    best = max((r for r in result["models"] if r["feature_set"] == "frequency"),
               key=lambda r: r["validation_accuracy"])
    assert result["primary_model"]["validation_accuracy"] == best["validation_accuracy"]
    for record in result["models"]:
        check = record["validation_resaved"]
        assert set(check) == {"as_is", "val_photo", "val_web", "same_history_accuracy"}
        assert record["validation_accuracy"] == pytest.approx(sum(check["as_is"].values()) / 2)
    table = (repo / "reports/r2_blocks/phase_6_results.md").read_text(encoding="utf-8")
    assert "Saved like a website" in table and "±" in table and "Â" not in table

    folds = joblib.load(repo / "artifacts/r2_blocks/models/frequency_svm.joblib").cv
    for train, held_out in folds:
        assert not set(train % images) & set(held_out % images)
        assert sorted({*(train // images), *(held_out // images)}) == [0, 1, 2]
        assert len(train) + len(held_out) == 3 * images


def test_folds_keep_copies_with_their_original():
    folds = [(np.array([0, 2]), np.array([1, 3])), (np.array([1, 3]), np.array([0, 2]))]
    (train, held_out), _ = _repeat_folds(folds, 4, 3, held_out=1)
    assert train.tolist() == [0, 2, 4, 6, 8, 10] and held_out.tolist() == [1, 3]
    assert _repeat_folds(folds, 4, 3, held_out=3)[0][1].tolist() == [1, 3, 5, 7, 9, 11]
    for (train, held_out), (same_train, same_held_out) in zip(folds, _repeat_folds(folds, 4, 1, held_out=1)):
        assert np.array_equal(train, same_train) and np.array_equal(held_out, same_held_out)


def test_history_check_counts_each_class_separately():
    class ReadsFirstColumn:
        def predict(self, values):
            return values[:, 0]

    labels = np.array([0, 0, 1, 1])
    column = lambda *values: np.array(values)[:, None]
    check = _resaved_check(ReadsFirstColumn(), column(0, 1, 1, 1),
                           {"val_photo": column(0, 0, 0, 1), "val_web": column(1, 1, 0, 0)}, labels)
    assert check == {"as_is": {"ai_found": 1.0, "real_kept": 0.5}, "val_photo": {"ai_found": 0.5, "real_kept": 1.0},
                     "val_web": {"ai_found": 0.0, "real_kept": 0.0}, "same_history_accuracy": 0.5}


def test_resume_reuses_finished_models(trained, monkeypatch):
    repo, cfg, _, result = trained
    monkeypatch.chdir(repo)
    report = repo / "reports/r2_blocks/phase_6_results.md"
    before = report.read_bytes()
    report.unlink()
    monkeypatch.setattr(train_module, "resumable_search", lambda *a, **k: pytest.fail("a finished model was retrained"))
    again = run_phase6(cfg, config_file=CONFIG, checkpoint_dir=repo / "checkpoints")
    assert again["models"] == result["models"] and report.read_bytes() == before


@pytest.mark.parametrize("problem,error,message", [
    ("missing", FileNotFoundError, "No train_web feature batches"),
    ("swapped", ValueError, "aidetect_split"),
    ("other images", ValueError, "do not match the images"),
])
def test_wrong_copies_stop_training(trained, tmp_path, monkeypatch, problem, error, message):
    repo, cfg, _, _ = trained
    monkeypatch.chdir(repo)
    cache = tmp_path / "cache"
    train, val, provenance = load_training_features(cfg, config_file=CONFIG, feature_cache_dir=cache)
    assert set(load_training_copies(cfg, train, val, provenance, feature_cache_dir=cache)) == set(COPY_SETS)
    if problem == "other images":
        path = cache / "val_web/batch_00000.parquet"
        table = pq.read_table(path)
        relabelled = [1 - label for label in table.column("label").to_pylist()]
        pq.write_table(table.set_column(table.schema.get_field_index("label"), "label", [relabelled]), path)
    else:
        shutil.rmtree(cache / "train_web")
        if problem == "swapped":
            shutil.copytree(cache / "train_photo", cache / "train_web")
    with pytest.raises(error, match=message):
        load_training_copies(cfg, train, val, provenance, feature_cache_dir=cache)


def test_freeze_notices_missing_block_columns(trained, tmp_path):
    repo, cfg, _, _ = trained
    options = dict(cfg=cfg, active_config_digest=config_hash(cfg), expected_rows=2 * ROWS["test"],
                   splits_digest=sha256_of_file(repo / "data/splits.csv"))
    batches = sorted((repo / "features/test_sealed").glob("*.parquet"))
    _validate_sealed_batch_metadata(batches, **options)
    incomplete = tmp_path / "batch_00000.parquet"
    pq.write_table(pq.read_table(batches[0]).drop(["block08_mean_00_00"]), incomplete)
    with pytest.raises(ValueError, match="feature_columns:block08_mean_00_00"):
        _validate_sealed_batch_metadata([incomplete], **options)


def test_frozen_profile_is_evaluated_once_and_served_with_the_same_scores(trained):
    """Keep this last among the tests that share the trained project: it freezes it."""
    repo, cfg, rows, result = trained
    target = repo / "reports/r2_blocks/practical_target.md"
    target.write_text(
        "# Synthetic protocol target\n\nStatus: Agreed\nMinimum validation accuracy: 0.75\n"
        "Rationale: Generated fixture only, not a research result.\nAgreed by: Fixture member\n"
        "Supervisor: Fixture supervisor\nDecision date: 2026-12-24\nR2 scope acceptance: Accepted\n")

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-b", "main")
    git("config", "user.name", "Synthetic Test")
    git("config", "user.email", "synthetic@example.invalid")
    git("add", ".")
    git("commit", "-m", "Synthetic fixture before freeze")
    freeze_phase7(cfg, config_file=CONFIG, repo_root=repo)
    git("add", ".")
    git("commit", "-m", "Synthetic fixture freeze")
    assert len(evaluate_test_once(cfg, config_file=CONFIG, repo_root=repo)["models"]) == 6

    predictions = pd.read_csv(repo / "reports/r2_blocks/test_predictions.csv")
    chosen = predictions[predictions["feature_set"].eq("frequency")
                         & predictions["model"].eq(result["primary_model"]["model"])].set_index("id")
    service = InferenceService(repo, {**load_config(PROJECT / "app/backend/settings.yaml"), "research_config": CONFIG})
    for row in rows[rows["split"].eq("test")].iloc[[0, -1]].itertuples():
        served = service.analyze((repo / "data" / row.rel_path).read_bytes())
        assert served["model"] == result["primary_model"]["artifact_key"]
        assert served["prediction"] == chosen.loc[row.id, "pred"]
        assert served["ai_probability"] == pytest.approx(chosen.loc[row.id, "prob"], abs=1e-12)
        assert len(served["rapsd"]["log_power"]) == cfg["rapsd_rings"]


def _flat(value, prefix=""):
    if isinstance(value, dict):
        return {key: item for name, part in value.items() for key, item in _flat(part, f"{prefix}{name}.").items()}
    return {prefix.rstrip("."): value}


def test_shipped_profile_changes_only_the_documented_settings():
    recorded, blocks = (_flat(load_config(PROJECT / name)) for name in ("config_r2_fast_rf_t4.yaml", CONFIG))
    changed = {key for key in recorded.keys() | blocks.keys() if recorded.get(key) != blocks.get(key)}
    assert changed == {
        # the two improvements
        "frequency.block_spectrum.sizes", "frequency.block_spectrum.max_order", "frequency.block_spectrum.power_floor",
        "extraction.resaved_copies.web_quality", "extraction.resaved_copies.web_subsampling",
        # separate outputs, CPU execution and records that belong to the earlier run
        "paths.features_root", "paths.reports_root", "paths.artifacts_root", "training.profile",
        "training.search_n_jobs", "training.search_space.xgb_fixed.device", "training.rf_search_amendment",
        "training.reuse_source_contract_sha256", "training.legacy_phase5_config_hashes",
        "training.phase5_feature_contract_sha256",
    }
    assert len(feature_names(load_config(PROJECT / CONFIG))) == 68 + 518
    for name in ("splits.json", "splits.sha256"):
        assert (PROJECT / "artifacts/r2_blocks" / name).read_bytes() == (PROJECT / "artifacts/r2" / name).read_bytes()

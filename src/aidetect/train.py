"""Leakage-conscious Phase 6 model selection using train and validation only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
import json
import math
import platform
from pathlib import Path
import re
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import loguniform, randint, uniform
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
import xgboost

from aidetect.block_spectrum import block_feature_names
from aidetect.feature_extraction import (
    SCHEMA_VERSION,
    energy_ratio_from_cumulative,
    feature_output_dir,
)
from aidetect.io_utils import config_hash, sha256_of_file
from aidetect.resaved_copies import COPY_SETS, PATCH_SET, copy_settings, patch_settings
from aidetect.training_checkpoints import TrainingCheckpoints
from aidetect.training_runtime import cache_training_batches, resumable_search, search_workers, verify_cuda_device


_DEFAULT_MODEL_ORDER = ("svm", "rf", "xgb")
_DEFAULT_FEATURE_SETS = ("frequency", "pixel")


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_pair(value: object, name: str, *, positive: bool = False) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two numeric bounds")
    low, high = (float(item) for item in value)
    if not np.isfinite([low, high]).all() or high < low or (positive and low <= 0.0):
        raise ValueError(f"{name} has invalid bounds")
    return low, high


def _integer_pair(value: object, name: str, *, positive: bool = False) -> tuple[int, int]:
    low, high = _finite_pair(value, name, positive=positive)
    if not low.is_integer() or not high.is_integer():
        raise ValueError(f"{name} bounds must be integers")
    return int(low), int(high)


def _training_config(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    training = _mapping(cfg.get("training"), "cfg['training']")
    order = tuple(training.get("model_order", _DEFAULT_MODEL_ORDER))
    if order != _DEFAULT_MODEL_ORDER:
        raise ValueError(f"training.model_order must be {_DEFAULT_MODEL_ORDER}")
    tie_order = tuple(training.get("primary_model_tie_order", order))
    if sorted(tie_order) != sorted(order):
        raise ValueError("training.primary_model_tie_order must list svm, rf, and xgb once")
    return training


def _peak_thresholds(cfg: Mapping[str, Any]) -> tuple[int, ...]:
    extraction = _mapping(cfg.get("extraction", {}), "cfg['extraction']")
    raw = extraction.get("peak_k_mad")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise ValueError("cfg['extraction']['peak_k_mad'] must be a non-empty sequence")
    values = tuple(_positive_int(value, "peak_k_mad value") for value in raw)
    if len(set(values)) != len(values):
        raise ValueError("peak_k_mad values must be unique")
    return values


def _r0_values(cfg: Mapping[str, Any]) -> tuple[int, ...]:
    training = _training_config(cfg)
    values = _mapping(training.get("r0"), "cfg['training']['r0']")
    low = _positive_int(values.get("min"), "training.r0.min")
    high = _positive_int(values.get("max"), "training.r0.max")
    step = _positive_int(values.get("step"), "training.r0.step")
    if high < low or (high - low) % step:
        raise ValueError("training.r0 bounds must form an inclusive regular grid")
    return tuple(range(low, high + 1, step))


def _column_sequence(frame: pd.DataFrame, prefix: str) -> list[str]:
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    matches = [(int(match.group(1)), name) for name in frame.columns if (match := pattern.match(str(name)))]
    matches.sort()
    indexes = [index for index, _ in matches]
    if not matches or indexes != list(range(len(matches))):
        raise ValueError(f"Feature columns {prefix}<index> must be contiguous from zero")
    return [name for _, name in matches]


def _threshold_suffix(value: int) -> str:
    return f"{value:g}"


def _whole_patch_matrix(
    frame: pd.DataFrame,
    cfg: Mapping[str, Any],
    *,
    r0: int,
    k_mad: int,
) -> tuple[np.ndarray, list[str]]:
    """Reconstruct a 68-value-style vector from Phase 5 summary columns."""
    rings = _positive_int(cfg.get("rapsd_rings"), "cfg['rapsd_rings']")
    image_size = _positive_int(cfg.get("image_size"), "cfg['image_size']")
    pixel_size = _positive_int(cfg.get("pixel_baseline_size"), "cfg['pixel_baseline_size']")
    energy_columns = _column_sequence(frame, "cumulative_energy_")
    expected_energy_count = math.ceil(math.sqrt(2.0) * (image_size // 2)) + 1
    if len(energy_columns) != expected_energy_count:
        raise ValueError(
            f"Expected {expected_energy_count} cumulative-energy columns for image_size={image_size}; "
            f"found {len(energy_columns)}"
        )
    rapsd_columns = _column_sequence(frame, "rapsd_ring_")
    if len(rapsd_columns) != rings:
        raise ValueError(f"Expected {rings} RAPSD columns; found {len(rapsd_columns)}")
    if "entropy" not in frame:
        raise ValueError("Feature rows are missing entropy")
    suffix = _threshold_suffix(k_mad)
    peak_count_column = f"peak_count_k{suffix}"
    peak_strength_column = f"peak_strength_k{suffix}"
    for name in (peak_count_column, peak_strength_column):
        if name not in frame:
            raise ValueError(f"Feature rows are missing {name}")

    cumulative = frame[energy_columns].to_numpy(dtype=np.float64, copy=True)
    frequency = _mapping(cfg.get("frequency", {}), "cfg['frequency']")
    epsilon = float(frequency.get("epsilon", 1.0e-12))
    energy_ratio = np.fromiter(
        (energy_ratio_from_cumulative(row, r0, epsilon) for row in cumulative),
        dtype=np.float64,
        count=len(frame),
    )
    values = np.column_stack(
        [
            energy_ratio,
            frame["entropy"].to_numpy(dtype=np.float64),
            frame[rapsd_columns].to_numpy(dtype=np.float64),
            frame[peak_count_column].to_numpy(dtype=np.float64),
            frame[peak_strength_column].to_numpy(dtype=np.float64),
        ]
    )
    names = [
        "energy_ratio",
        "spectral_entropy",
        *[f"rapsd_ring_{index:02d}" for index in range(rings)],
        "peak_count",
        "peak_strength",
    ]
    if values.shape != (len(frame), len(names)) or not np.isfinite(values).all():
        raise ValueError("Reconstructed frequency features are not finite or have an invalid shape")
    return values, names


def make_frequency_matrix(
    frame: pd.DataFrame,
    cfg: Mapping[str, Any],
    *,
    r0: int,
    k_mad: int,
) -> tuple[np.ndarray, list[str]]:
    """Return the frequency vectors in the order of ``features.feature_names``."""
    values, names = _whole_patch_matrix(frame, cfg, r0=r0, k_mad=k_mad)
    block_names = block_feature_names(cfg)
    if block_names:
        missing = [name for name in block_names if name not in frame]
        if missing:
            raise ValueError(f"Feature rows are missing {len(missing)} block-spectrum columns")
        blocks = frame[block_names].to_numpy(dtype=np.float64)
        if not np.isfinite(blocks).all():
            raise ValueError("Block-spectrum feature values contain NaN or Inf")
        values, names = np.column_stack([values, blocks]), [*names, *block_names]
    return values, names


def make_pixel_matrix(frame: pd.DataFrame, cfg: Mapping[str, Any]) -> tuple[np.ndarray, list[str]]:
    size = _positive_int(cfg.get("pixel_baseline_size"), "cfg['pixel_baseline_size']")
    columns = _column_sequence(frame, "pixel_")
    if len(columns) != size * size:
        raise ValueError(f"Expected {size * size} pixel columns; found {len(columns)}")
    values = frame[columns].to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Pixel feature values contain NaN or Inf")
    return values, [f"pixel_{index:04d}" for index in range(len(columns))]


def make_stratified_folds(
    labels: Sequence[int], *, folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Materialize one reusable shuffled stratified fold set for all searches."""
    y = np.asarray(labels)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("labels must be a one-dimensional binary vector using 0/1")
    counts = np.bincount(y.astype(np.int64), minlength=2)
    if counts.min() < folds:
        raise ValueError(f"Each class needs at least {folds} training rows; counts are {counts.tolist()}")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    result = [(train.copy(), valid.copy()) for train, valid in splitter.split(np.zeros(len(y)), y)]
    validation_counts = np.zeros(len(y), dtype=np.int64)
    for train, valid in result:
        if np.intersect1d(train, valid).size or len(train) + len(valid) != len(y):
            raise RuntimeError("A stratified fold has overlapping or missing indices")
        validation_counts[valid] += 1
    if not np.all(validation_counts == 1):
        raise RuntimeError("Stratified folds do not form one complete validation partition")
    return result


def _folds_by_image(
    folds: Sequence[tuple[np.ndarray, np.ndarray]], owner: np.ndarray, *, hold_out_copies: bool
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extend folds of original images to every row made from them.

    ``owner`` names the original image of each row; the originals come first, in
    their own order. An image, its copies and its extra patches always stay on the
    same side of a fold. The held-out side can be limited to the originals.
    """
    def rows_of(images: np.ndarray) -> np.ndarray:
        return np.flatnonzero(np.isin(owner, images))

    return [(rows_of(train), rows_of(valid) if hold_out_copies else valid) for train, valid in folds]


def assert_scaler_is_fold_local(
    values: np.ndarray,
    labels: Sequence[int],
    pipeline: Pipeline,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> None:
    """Prove each cloned pipeline scaler is fitted only on its CV training fold."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Leakage check requires an sklearn Pipeline")
    step_names = [name for name, _ in pipeline.steps]
    if "scale" not in step_names or "classifier" not in step_names:
        raise ValueError("Pipeline must contain ordered 'scale' and 'classifier' steps")
    if step_names.index("scale") > step_names.index("classifier"):
        raise ValueError("StandardScaler must run before the classifier")
    if not isinstance(pipeline.named_steps["scale"], StandardScaler):
        raise TypeError("Pipeline 'scale' step must be StandardScaler")
    x = np.asarray(values, dtype=np.float64)
    y = np.asarray(labels)
    if x.ndim != 2 or len(x) != len(y):
        raise ValueError("values and labels must have matching row counts")
    for train_indices, valid_indices in folds:
        if len(train_indices) >= len(x) or np.intersect1d(train_indices, valid_indices).size:
            raise ValueError("Each fold must hold out rows from scaler fitting")
        fitted = clone(pipeline).fit(x[train_indices], y[train_indices])
        scaler = fitted.named_steps["scale"]
        expected = StandardScaler().fit(x[train_indices])
        if scaler.n_samples_seen_ != len(train_indices):
            raise AssertionError("StandardScaler saw rows outside the current training fold")
        if not np.allclose(scaler.mean_, expected.mean_) or not np.allclose(
            scaler.var_, expected.var_
        ):
            raise AssertionError("StandardScaler statistics differ from the current training fold")


def _estimator(name: str, cfg: Mapping[str, Any]) -> Any:
    training = _training_config(cfg)
    seed = _positive_int(cfg.get("seed"), "cfg['seed']")
    n_jobs = _positive_int(training.get("estimator_n_jobs"), "training.estimator_n_jobs")
    if name == "svm":
        return SVC(kernel="rbf")
    if name == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
    if name == "xgb":
        fixed = _mapping(training.get("search_space", {}).get("xgb_fixed"), "training.search_space.xgb_fixed")
        return XGBClassifier(
            **dict(fixed),
            random_state=seed,
            n_jobs=n_jobs,
        )
    raise ValueError(f"Unknown model {name!r}")


def make_pipeline(name: str, cfg: Mapping[str, Any]) -> Pipeline:
    """Build the common scaler-plus-classifier pipeline used inside CV."""
    return Pipeline([("scale", StandardScaler()), ("classifier", _estimator(name, cfg))])


def search_space(name: str, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Translate the configured PRD ranges to SciPy distributions/lists."""
    training = _training_config(cfg)
    spaces = _mapping(training.get("search_space"), "training.search_space")
    values = _mapping(spaces.get(name), f"training.search_space.{name}")
    if name == "svm":
        c_bounds = _finite_pair(values.get("C_loguniform"), "SVM C_loguniform", positive=True)
        gamma_bounds = _finite_pair(
            values.get("gamma_loguniform"), "SVM gamma_loguniform", positive=True
        )
        result = {
            "classifier__C": loguniform(*c_bounds),
            "classifier__gamma": loguniform(*gamma_bounds),
        }
    elif name == "rf":
        n_estimators = _integer_pair(
            values.get("n_estimators"), "RF n_estimators", positive=True
        )
        leaf = _integer_pair(
            values.get("min_samples_leaf"), "RF min_samples_leaf", positive=True
        )
        result = {
            "classifier__n_estimators": randint(n_estimators[0], n_estimators[1] + 1),
            "classifier__max_depth": list(values.get("max_depth", [])),
            "classifier__min_samples_leaf": randint(leaf[0], leaf[1] + 1),
            "classifier__max_features": list(values.get("max_features", [])),
        }
    elif name == "xgb":
        n_estimators = _integer_pair(
            values.get("n_estimators"), "XGB n_estimators", positive=True
        )
        max_depth = _integer_pair(
            values.get("max_depth"), "XGB max_depth", positive=True
        )
        lr = _finite_pair(values.get("learning_rate_uniform"), "XGB learning_rate_uniform")
        subsample = _finite_pair(values.get("subsample_uniform"), "XGB subsample_uniform")
        colsample = _finite_pair(
            values.get("colsample_bytree_uniform"), "XGB colsample_bytree_uniform"
        )
        result = {
            "classifier__n_estimators": randint(n_estimators[0], n_estimators[1] + 1),
            "classifier__max_depth": randint(max_depth[0], max_depth[1] + 1),
            "classifier__learning_rate": uniform(lr[0], lr[1] - lr[0]),
            "classifier__subsample": uniform(subsample[0], subsample[1] - subsample[0]),
            "classifier__colsample_bytree": uniform(colsample[0], colsample[1] - colsample[0]),
        }
    else:
        raise ValueError(f"Unknown model {name!r}")
    allowed = set(make_pipeline(name, cfg).get_params(deep=True))
    unknown = sorted(set(result) - allowed)
    if unknown:
        raise ValueError(f"Search parameters are not accepted by {name}: {unknown}")
    if any(not isinstance(item, (list, tuple)) or len(item) == 0 for item in result.values() if isinstance(item, list)):
        raise ValueError(f"Search space for {name} contains an empty parameter list")
    return result


def choose_frequency_features(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, list[str]]:
    """Choose r0/k_mad using a default RF fitted on train and scored on val.

    Only the whole-patch features are compared, because block features do not
    depend on these two settings.
    """
    train_y = train_frame["label"].to_numpy(dtype=np.int64)
    val_y = val_frame["label"].to_numpy(dtype=np.int64)
    thresholds = _peak_thresholds(cfg)
    seed = _positive_int(cfg.get("seed"), "cfg['seed']")
    training = _training_config(cfg)
    n_jobs = _positive_int(training.get("estimator_n_jobs"), "training.estimator_n_jobs")
    scores: list[dict[str, Any]] = []
    best: tuple[float, int, int] | None = None
    for r0 in _r0_values(cfg):
        for k_mad in thresholds:
            train_x, names = _whole_patch_matrix(train_frame, cfg, r0=r0, k_mad=k_mad)
            val_x, val_names = _whole_patch_matrix(val_frame, cfg, r0=r0, k_mad=k_mad)
            if names != val_names:
                raise ValueError("Train and validation frequency feature names differ")
            selector = RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
            selector.fit(train_x, train_y)
            score = float(accuracy_score(val_y, selector.predict(val_x)))
            scores.append({"r0": r0, "k_mad": k_mad, "validation_accuracy": score})
            if best is None or score > best[0] or (
                score == best[0] and (r0, k_mad) < (best[1], best[2])
            ):
                best = (score, r0, k_mad)
    if best is None:
        raise RuntimeError("Feature-selection grid was empty")
    record = {
        "r0": best[1],
        "k_mad": best[2],
        "validation_accuracy": best[0],
        "selection_rule": "highest validation accuracy; ties use smallest r0, then smallest k_mad",
        "candidates": scores,
    }
    train_x, names = make_frequency_matrix(train_frame, cfg, r0=best[1], k_mad=best[2])
    val_x, _ = make_frequency_matrix(val_frame, cfg, r0=best[1], k_mad=best[2])
    return record, train_x, val_x, names


def _validate_frames(train: pd.DataFrame, val: pd.DataFrame, cfg: Mapping[str, Any]) -> None:
    required = {"id", "label", "group_id", "split"}
    for name, frame, expected_split in (("train", train, "train"), ("val", val, "val")):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} features are missing columns: {missing}")
        if frame.empty or set(frame["split"].astype(str)) != {expected_split}:
            raise ValueError(f"{name} feature rows must all have split={expected_split!r}")
        if frame["id"].isna().any() or frame["id"].astype(str).str.len().eq(0).any():
            raise ValueError(f"{name} feature rows contain a missing or empty ID")
        if frame["id"].astype(str).duplicated().any():
            raise ValueError(f"{name} feature rows contain duplicate IDs")
        if frame["label"].isna().any():
            raise ValueError(f"{name} feature rows contain a missing label")
        numeric_labels = pd.to_numeric(frame["label"], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(numeric_labels).all() or not np.isin(numeric_labels, [0, 1]).all():
            raise ValueError(f"{name} labels must use the binary convention real=0, AI=1")
        labels = set(numeric_labels.astype(np.int64))
        if labels != {0, 1}:
            raise ValueError(f"{name} feature rows must contain both binary labels 0 and 1")
        counts = pd.Series(numeric_labels.astype(np.int64)).value_counts()
        if counts[0] != counts[1]:
            raise ValueError(f"{name} rows must be exactly class-balanced; got {counts.to_dict()}")
        if frame["group_id"].isna().any() or frame["group_id"].astype(str).str.len().eq(0).any():
            raise ValueError(f"{name} rows contain a missing or empty group_id")
        make_pixel_matrix(frame, cfg)

    if set(train["id"].astype(str)) & set(val["id"].astype(str)):
        raise ValueError("Image IDs cross the train/validation boundary")
    if set(train["group_id"].astype(str)) & set(val["group_id"].astype(str)):
        raise ValueError("Duplicate groups cross the train/validation boundary")


def _split_digest(artifacts_root: Path) -> str:
    path = artifacts_root / "splits.sha256"
    if not path.is_file():
        raise FileNotFoundError(f"Immutable split digest is required at {path}")
    digest = path.read_text(encoding="ascii").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"Invalid SHA-256 digest in {path}")
    return digest


def _validate_batch_metadata(
    features_root: Path,
    split: str,
    cfg: Mapping[str, Any],
    *,
    config_digest: str,
    splits_digest: str,
) -> tuple[list[Path], str]:
    directory = feature_output_dir(features_root, split)
    paths = sorted(directory.glob("batch_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No {split} feature batches found under {directory}")
    extraction = _peak_thresholds(cfg)
    legacy_hashes = tuple(
        str(value).lower()
        for value in _training_config(cfg).get("legacy_phase5_config_hashes", [])
    )
    current_hash = config_digest
    expected_contract = str(
        _training_config(cfg).get("phase5_feature_contract_sha256", "")
    ).lower()
    feature_contract = {
        name: cfg[name]
        for name in (
            "image_size",
            "rapsd_rings",
            "pixel_baseline_size",
            "preprocess",
            "frequency",
            "extraction",
        )
    }
    legacy_contract_matches = config_hash(feature_contract) == expected_contract
    expected = {
        b"aidetect_schema_version": str(SCHEMA_VERSION).encode("ascii"),
        b"aidetect_splits_sha256": splits_digest.encode("ascii"),
        b"aidetect_split": split.encode("ascii"),
        b"aidetect_image_side": str(_positive_int(cfg.get("image_size"), "image_size")).encode("ascii"),
        b"aidetect_rapsd_rings": str(_positive_int(cfg.get("rapsd_rings"), "rapsd_rings")).encode("ascii"),
        b"aidetect_pixel_baseline_size": str(
            _positive_int(cfg.get("pixel_baseline_size"), "pixel_baseline_size")
        ).encode("ascii"),
        b"aidetect_peak_k_mad": json.dumps(list(extraction)).encode("ascii"),
    }
    for batch_index, path in enumerate(paths):
        metadata = pq.read_metadata(path).metadata or {}
        expected[b"aidetect_batch_index"] = str(batch_index).encode("ascii")
        mismatches = [key.decode("ascii") for key, value in expected.items() if metadata.get(key) != value]
        stored_config_hash = metadata.get(b"aidetect_config_hash", b"").decode("ascii").lower()
        if stored_config_hash != current_hash and stored_config_hash not in legacy_hashes:
            mismatches.append("aidetect_config_hash")
        if stored_config_hash in legacy_hashes and not legacy_contract_matches:
            raise ValueError(
                "Legacy Phase 5 feature batches are compatible only while the recorded "
                "preprocessing/frequency feature contract remains unchanged"
            )
        if mismatches:
            raise ValueError(
                f"Feature batch {path} has incompatible provenance metadata: {', '.join(mismatches)}"
            )
        batch_ids = [str(value) for value in pq.read_table(path, columns=["id"]).column("id").to_pylist()]
        batch_digest = hashlib.sha256("\n".join(batch_ids).encode("utf-8")).hexdigest()
        if metadata.get(b"aidetect_batch_ids_sha256") != batch_digest.encode("ascii"):
            raise ValueError(f"Feature batch {path} ID digest does not match its row IDs")
    source_hashes = {
        pq.read_metadata(path).metadata[b"aidetect_config_hash"].decode("ascii").lower()
        for path in paths
    }
    if len(source_hashes) != 1:
        raise ValueError(f"{split} feature batches mix configuration hashes")
    return paths, source_hashes.pop()


def load_training_features(
    cfg: Mapping[str, Any],
    *,
    config_file: str | Path,
    feature_cache_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load and validate train/val only; this function never opens test_sealed."""
    paths = _mapping(cfg.get("paths", {}), "cfg['paths']")
    features_root = Path(paths.get("features_root", "features"))
    artifacts_root = Path(paths.get("artifacts_root", "artifacts"))
    data_root = Path(paths.get("data_root", "data"))
    if (artifacts_root / "FREEZE.lock").exists():
        raise RuntimeError("Phase 6 training must finish before the Phase 7 FREEZE.lock")
    digest = _split_digest(artifacts_root)
    split_path = data_root / "splits.csv"
    if not split_path.is_file():
        raise FileNotFoundError(f"Immutable split file is required at {split_path}")
    if sha256_of_file(split_path) != digest:
        raise ValueError("data_root/splits.csv does not match artifacts/splits.sha256")
    config_digest = config_hash(dict(cfg))
    if feature_cache_dir is not None:
        cache = Path(feature_cache_dir)
        for root in (data_root, artifacts_root, Path(paths.get("reports_root", "reports"))):
            if cache.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(cache.resolve()):
                raise ValueError("Feature cache must be separate from research inputs/outputs")
        cache_training_batches(features_root, cache)
        features_root = cache
    train_paths, train_config_digest = _validate_batch_metadata(
        features_root, "train", cfg, config_digest=config_digest, splits_digest=digest
    )
    val_paths, val_config_digest = _validate_batch_metadata(
        features_root, "val", cfg, config_digest=config_digest, splits_digest=digest
    )
    if train_config_digest != val_config_digest:
        raise ValueError("Train and validation features were generated from different configurations")
    from aidetect.feature_extraction import read_feature_batches

    train = read_feature_batches(features_root, "train", artifacts_root=artifacts_root)
    val = read_feature_batches(features_root, "val", artifacts_root=artifacts_root)
    _validate_frames(train, val, cfg)
    provenance = {
        "config_sha256": config_digest,
        "feature_config_sha256": train_config_digest,
        "splits_sha256": digest,
        "feature_batches": {
            split: [
                {"path": path.relative_to(features_root).as_posix(), "sha256": sha256_of_file(path)}
                for path in files
            ]
            for split, files in (("train", train_paths), ("val", val_paths))
        },
        "config_file": str(config_file),
    }
    return train, val, provenance


def load_training_copies(
    cfg: Mapping[str, Any],
    train: pd.DataFrame,
    val: pd.DataFrame,
    provenance: dict[str, Any],
    *,
    feature_cache_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load the re-saved copies, if configured, and record their hashes in ``provenance``.

    Every copy set must hold exactly the images of its split, in the same order.
    Extra patches must come from training images. Training rows get an ``owner``
    column: the position of their original image in ``train``.
    """
    if copy_settings(cfg) is None:
        return {}
    from aidetect.feature_extraction import read_feature_batches

    features_root = Path(feature_cache_dir or cfg["paths"]["features_root"])
    identity = ["id", "label", "group_id", "split"]
    image = [*identity[1:], "rel_path"]
    copies = {}
    for name in (*COPY_SETS, *([PATCH_SET] if patch_settings(cfg) else [])):
        paths, _ = _validate_batch_metadata(
            features_root,
            name,
            cfg,
            config_digest=provenance["config_sha256"],
            splits_digest=provenance["splits_sha256"],
        )
        frame = read_feature_batches(features_root, name)
        if name == PATCH_SET:
            owner = pd.Index(train["rel_path"]).get_indexer(frame["rel_path"])
            if (owner < 0).any() or not frame[image].equals(train[image].iloc[owner].reset_index(drop=True)):
                raise ValueError("The extra patches do not match the training images")
            frame = frame.assign(owner=owner)
        else:
            originals = train if name.startswith("train_") else val
            if not frame[identity].equals(originals[identity]):
                raise ValueError(f"The {name} copies do not match the images of their split")
            if originals is train:
                frame = frame.assign(owner=np.arange(len(train)))
        copies[name] = frame
        provenance["feature_batches"][name] = [
            {"path": path.relative_to(features_root).as_posix(), "sha256": sha256_of_file(path)}
            for path in paths
        ]
    return copies


def _digest_ids(values: Sequence[object]) -> str:
    payload = "\n".join(sorted(str(value) for value in values)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _folds_digest(folds: Sequence[tuple[np.ndarray, np.ndarray]]) -> str:
    digest = hashlib.sha256()
    for train, valid in folds:
        digest.update(np.asarray(train, dtype="<i8").tobytes())
        digest.update(b"|")
        digest.update(np.asarray(valid, dtype="<i8").tobytes())
        digest.update(b"\n")
    return digest.hexdigest()


def _metrics(model: Any, values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    predictions = np.asarray(model.predict(values), dtype=np.int64)
    probabilities = np.asarray(model.predict_proba(values), dtype=np.float64)
    classes = list(np.asarray(model.classes_).tolist())
    if 1 not in classes or probabilities.ndim != 2:
        raise ValueError("Classifier does not expose a probability column for AI label 1")
    positive = probabilities[:, classes.index(1)]
    if not np.isfinite(positive).all() or np.any((positive < 0.0) | (positive > 1.0)):
        raise ValueError("Classifier returned invalid validation probabilities")
    return {
        "validation_accuracy": float(accuracy_score(labels, predictions)),
        "validation_roc_auc": float(roc_auc_score(labels, positive)),
        "validation_brier_score": float(brier_score_loss(labels, positive)),
    }


def _resaved_check(
    model: Any, originals: np.ndarray, copies: Mapping[str, np.ndarray], labels: np.ndarray
) -> dict[str, Any]:
    """Score validation images as they are and after saving them again.

    ``same_history_accuracy`` compares AI images saved once like a photo with the
    photos as they are, so neither class can be recognised by its file history.
    """
    def rates(values: np.ndarray) -> dict[str, float]:
        predictions = np.asarray(model.predict(values), dtype=np.int64)
        return {
            "ai_found": float(np.mean(predictions[labels == 1] == 1)),
            "real_kept": float(np.mean(predictions[labels == 0] == 0)),
        }

    result = {"as_is": rates(originals), **{name: rates(values) for name, values in copies.items()}}
    same_history = (result["val_photo"]["ai_found"] + result["as_is"]["real_kept"]) / 2
    return {**result, "same_history_accuracy": same_history}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Cannot serialize non-finite training result")
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_model(path: Path, model: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        joblib.dump(model, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_importance(
    reports_root: Path,
    model_name: str,
    values: np.ndarray,
    names: Sequence[str],
    top_n: int,
    figure_dpi: int,
) -> tuple[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(values) != len(names) or not np.isfinite(values).all():
        raise ValueError("Feature importance values and names are invalid")
    ordered = sorted(range(len(names)), key=lambda index: (-float(values[index]), str(names[index])))
    selected = ordered[: min(top_n, len(ordered))]
    report_dir = reports_root / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / f"phase_6_feature_importance_frequency_{model_name}.csv"
    png_path = report_dir / f"phase_6_feature_importance_frequency_{model_name}.png"
    frame = pd.DataFrame(
        [{"feature": names[index], "importance": float(values[index])} for index in selected]
    )
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    figure, axis = plt.subplots(figsize=(9, max(4.0, len(selected) * 0.28)))
    display = frame.iloc[::-1]
    axis.barh(display["feature"], display["importance"], color="steelblue")
    axis.set_xlabel("Feature importance")
    axis.set_title(f"Top {len(selected)} frequency features: {model_name.upper()} (descriptive)")
    figure.tight_layout()
    figure.savefig(png_path, dpi=figure_dpi)
    plt.close(figure)
    return str(csv_path), str(png_path)


def _format_results_markdown(results: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Phase 6 training results",
        "",
        "Validation metrics are computed on validation rows only. No test features are read here.",
        "",
        "| Feature set | Model | CV accuracy (mean ± SD) | Validation accuracy | Validation ROC-AUC | Validation Brier |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            "| {feature_set} | {model} | {cv_mean:.4f} ± {cv_sd:.4f} | "
            "{validation_accuracy:.4f} | {validation_roc_auc:.4f} | {validation_brier_score:.4f} |".format(
                **result
            )
        )
    lines.append("")
    if any("validation_resaved" in result for result in results):
        lines.extend(_format_resaved_markdown(results))
    lines.append("Feature importance plots are descriptive and do not affect model selection.")
    return "\n".join(lines) + "\n"


def _format_resaved_markdown(results: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "## Validation images after saving them again",
        "",
        "Each cell shows AI images found / real photos kept. The copies were saved once more as a JPEG:",
        "like one of the real training photos, or at the lower quality websites use. Same file history",
        "is the accuracy on AI images saved like a photo and photos as they are. These checks did not",
        "choose a model or a setting.",
        "",
        "| Feature set | Model | As they are | Saved like a photo | Saved like a website | Same file history |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        check = result["validation_resaved"]
        cells = [
            f"{check[name]['ai_found']:.4f} / {check[name]['real_kept']:.4f}"
            for name in ("as_is", "val_photo", "val_web")
        ]
        lines.append(
            f"| {result['feature_set']} | {result['model']} | {' | '.join(cells)} | "
            f"{check['same_history_accuracy']:.4f} |"
        )
    return [*lines, ""]


def _phase6_output_paths(artifacts_root: Path, reports_root: Path) -> list[Path]:
    return [
        artifacts_root / "feature_choice.json",
        artifacts_root / "primary_model.json",
        artifacts_root / "versions.json",
        artifacts_root / "training_results.json",
        reports_root / "phase_6_results.json",
        reports_root / "phase_6_results.md",
        reports_root / "figures" / "phase_6_feature_importance_frequency_rf.csv",
        reports_root / "figures" / "phase_6_feature_importance_frequency_rf.png",
        reports_root / "figures" / "phase_6_feature_importance_frequency_xgb.csv",
        reports_root / "figures" / "phase_6_feature_importance_frequency_xgb.png",
        *[
            artifacts_root / "models" / f"{feature_set}_{model}.joblib"
            for feature_set in _DEFAULT_FEATURE_SETS
            for model in _DEFAULT_MODEL_ORDER
        ],
    ]


def _assert_outputs_absent(artifacts_root: Path, reports_root: Path) -> None:
    existing = [str(path) for path in _phase6_output_paths(artifacts_root, reports_root) if path.exists()]
    if existing:
        raise FileExistsError(
            "Phase 6 outputs already exist; inspect and archive them before a new run: "
            + ", ".join(existing)
        )


def _checkpoint_contract(
    cfg: Mapping[str, Any], provenance: Mapping[str, Any],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Bind only train/val inputs, exact code/environment, config and shared CV."""
    package = Path(__file__).resolve().parent
    project = package.parents[1]
    source_files = {f"aidetect/{p.name}": sha256_of_file(p) for p in sorted(package.glob("*.py"))}
    for relative in ("scripts/train_models.py", "requirements.txt"):
        path = project / relative
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint provenance requires source checkout file: {path}")
        source_files[relative] = sha256_of_file(path)
    return {
        "config_sha256": config_hash(dict(cfg)),
        "config_file": provenance["config_file"],
        "feature_config_sha256": provenance["feature_config_sha256"],
        "splits_sha256": provenance["splits_sha256"],
        "feature_batches": provenance["feature_batches"],
        "cv_splits_sha256": _folds_digest(folds),
        "source_sha256": source_files,
        "versions": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "scipy", "pandas", "pyarrow", "pillow",
                                            "scikit-learn", "xgboost", "joblib", "matplotlib")}},
    }


def run_phase6(
    cfg: Mapping[str, Any], *, config_file: str | Path = "config.yaml",
    checkpoint_dir: str | Path | None = None,
    feature_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run feature selection and six matched searches using train/validation only."""
    training = _training_config(cfg)
    paths_cfg = _mapping(cfg.get("paths", {}), "cfg['paths']")
    artifacts_root = Path(paths_cfg.get("artifacts_root", "artifacts"))
    reports_root = Path(paths_cfg.get("reports_root", "reports"))
    if checkpoint_dir is None:
        _assert_outputs_absent(artifacts_root, reports_root)
    else:
        checkpoint_root = Path(checkpoint_dir).resolve()
        for key in ("features_root", "data_root"):
            if checkpoint_root.is_relative_to(Path(paths_cfg[key]).resolve()):
                raise ValueError("Checkpoints must be outside feature and image input directories")
        if checkpoint_root in {artifacts_root.resolve(), reports_root.resolve(),
                               (artifacts_root / "models").resolve()}:
            raise ValueError("Use a separate checkpoint directory, not a final output directory")
    train_frame, val_frame, provenance = load_training_features(
        cfg, config_file=config_file, feature_cache_dir=feature_cache_dir)
    _validate_frames(train_frame, val_frame, cfg)
    copies = load_training_copies(
        cfg, train_frame, val_frame, provenance, feature_cache_dir=feature_cache_dir)

    train_y = train_frame["label"].to_numpy(dtype=np.int64)
    val_y = val_frame["label"].to_numpy(dtype=np.int64)
    seed = _positive_int(cfg.get("seed"), "cfg['seed']")
    folds_count = _positive_int(cfg.get("cv_folds"), "cfg['cv_folds']")
    iterations = _positive_int(cfg.get("search_iters"), "cfg['search_iters']")
    scoring = str(training.get("scoring", "accuracy"))
    if scoring != "accuracy":
        raise ValueError("Phase 6 hyperparameter searches must use accuracy scoring")
    search_n_jobs = _positive_int(training.get("search_n_jobs"), "training.search_n_jobs")
    folds = make_stratified_folds(train_y, folds=folds_count, seed=seed)
    cv_digest = _folds_digest(folds)

    context = (TrainingCheckpoints(checkpoint_dir, _checkpoint_contract(cfg, provenance, folds))
               if checkpoint_dir is not None else nullcontext(None))
    with context as checkpoints:
        if checkpoints is not None:
            checkpoints.validate_outputs(_phase6_output_paths(artifacts_root, reports_root))
        verify_cuda_device(dict(cfg))
        # Each fit has one estimator/BLAS thread; parallelism is across CV folds.
        with joblib.parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(limits=1):
            return _fit_phase6(cfg, train_frame, val_frame, copies, provenance, folds, checkpoints)


def _fit_phase6(
    cfg: Mapping[str, Any], train_frame: pd.DataFrame, val_frame: pd.DataFrame,
    copies: Mapping[str, pd.DataFrame],
    provenance: dict[str, Any], folds: Sequence[tuple[np.ndarray, np.ndarray]],
    checkpoints: TrainingCheckpoints | None,
) -> dict[str, Any]:
    training = _training_config(cfg)
    artifacts_root = Path(cfg["paths"]["artifacts_root"])
    reports_root = Path(cfg["paths"]["reports_root"])
    train_y = train_frame["label"].to_numpy(dtype=np.int64)
    val_y = val_frame["label"].to_numpy(dtype=np.int64)
    seed, folds_count, iterations = int(cfg["seed"]), int(cfg["cv_folds"]), int(cfg["search_iters"])
    scoring = str(training.get("scoring", "accuracy"))
    device = str(training.get("search_space", {}).get("xgb_fixed", {}).get("device", "cpu"))
    search_n_jobs = search_workers(dict(training))
    cv_digest = _folds_digest(folds)
    if checkpoints is not None:
        checkpoints.progress("feature_selection")
    cached_choice = checkpoints.load("feature_choice") if checkpoints is not None else None
    if cached_choice is None:
        choice, frequency_train, frequency_val, frequency_names = choose_frequency_features(
            train_frame, val_frame, cfg
        )
        if checkpoints is not None:
            checkpoints.save("feature_choice", choice)
    else:
        choice = cached_choice[0]
        if choice["r0"] not in _r0_values(cfg) or choice["k_mad"] not in _peak_thresholds(cfg):
            raise ValueError("Checkpoint feature choice is outside the configured grid")
        frequency_train, frequency_names = make_frequency_matrix(
            train_frame, cfg, r0=choice["r0"], k_mad=choice["k_mad"])
        frequency_val, _ = make_frequency_matrix(
            val_frame, cfg, r0=choice["r0"], k_mad=choice["k_mad"])
    pixel_train, pixel_names = make_pixel_matrix(train_frame, cfg)
    pixel_val, val_pixel_names = make_pixel_matrix(val_frame, cfg)
    if pixel_names != val_pixel_names:
        raise ValueError("Train and validation pixel feature names differ")
    feature_matrices = {
        "frequency": (frequency_train, frequency_val, frequency_names),
        "pixel": (pixel_train, pixel_val, pixel_names),
    }
    copy_matrices = {
        "frequency": {name: make_frequency_matrix(
            frame, cfg, r0=choice["r0"], k_mad=choice["k_mad"])[0] for name, frame in copies.items()},
        "pixel": {name: make_pixel_matrix(frame, cfg)[0] for name, frame in copies.items()},
    }
    # Training copies are stacked below their originals and always share their fold. The search
    # scores originals only, so its accuracy means the same with and without copies. Calibration
    # also sees held-out copies, because an uploaded image can have either file history.
    fitted_copies = [name for name in copies if name.startswith("train_")]
    owner = np.concatenate([np.arange(len(train_y)), *(copies[name]["owner"] for name in fitted_copies)])
    fit_y = train_y[owner]
    search_folds = _folds_by_image(folds, owner, hold_out_copies=False)
    calibration_folds = (
        _folds_by_image(folds, owner, hold_out_copies=True)
        if fitted_copies
        else StratifiedKFold(n_splits=folds_count, shuffle=True, random_state=seed)
    )

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    for feature_set in _DEFAULT_FEATURE_SETS:
        x_train, x_val, names = feature_matrices[feature_set]
        val_copies = {}
        if copies:
            matrices = copy_matrices[feature_set]
            x_train = np.vstack([x_train, *(matrices[name] for name in fitted_copies)])
            val_copies = {name: m for name, m in matrices.items() if name.startswith("val_")}
        for model_name in _DEFAULT_MODEL_ORDER:
            key = f"{feature_set}_{model_name}"
            cached = checkpoints.load(key) if checkpoints is not None else None
            if cached is not None:
                payload, fitted = cached
                result = payload["result"]
                if (payload["feature_names"] != names or result["key"] != key
                    or result["feature_set"] != feature_set or result["model"] != model_name
                    or result["feature_count"] != len(names)):
                    raise ValueError(f"Checkpoint model/schema mismatch: {key}")
                for metric, value in _metrics(fitted, x_val, val_y).items():
                    if not np.isclose(value, result[metric], rtol=0, atol=1e-12):
                        raise ValueError(f"Checkpoint validation metrics mismatch: {key}")
                if val_copies and _resaved_check(fitted, x_val, val_copies, val_y) != result["validation_resaved"]:
                    raise ValueError(f"Checkpoint check on re-saved images mismatch: {key}")
                fitted_models[key] = fitted
                results.append(result)
                checkpoints.progress("reused", key)
                continue
            if checkpoints is not None:
                checkpoints.progress("search", key)
            else:
                print(f"[Phase 6] search: {key}", file=sys.stderr, flush=True)
            pipeline = make_pipeline(model_name, cfg)
            parameter_distributions = search_space(model_name, cfg)
            workers = search_workers(dict(training), device=device if model_name == "xgb" else "cpu")
            started = time.perf_counter()
            if training.get("resume_candidates", False):
                search = resumable_search(
                    pipeline, parameter_distributions, iterations=iterations, seed=seed,
                    folds=search_folds, values=x_train, labels=fit_y, workers=workers,
                    checkpoints=checkpoints, key=key)
            else:
                search = RandomizedSearchCV(
                    estimator=pipeline,
                    param_distributions=parameter_distributions,
                    n_iter=iterations,
                    scoring=scoring,
                    n_jobs=workers,
                    pre_dispatch=workers,
                    cv=search_folds,
                    random_state=seed,
                    refit=True,
                    error_score="raise",
                    return_train_score=False,
                    verbose=1,
                )
                search.fit(x_train, fit_y)
            print(f"[Phase 6] {key} search/refit elapsed: {time.perf_counter() - started:.1f}s", flush=True)
            if checkpoints is not None:
                checkpoints.progress("calibration" if model_name == "svm" else "refit", key)
            if model_name == "svm":
                calibration_cfg = _mapping(
                    training.get("calibration", {}), "training.calibration"
                )
                fitted = CalibratedClassifierCV(
                    estimator=clone(search.best_estimator_),
                    method=str(calibration_cfg.get("method", "sigmoid")),
                    cv=calibration_folds,
                    n_jobs=search_n_jobs,
                )
                fitted.fit(x_train, fit_y)
            else:
                fitted = search.best_estimator_

            metrics = _metrics(fitted, x_val, val_y)
            if val_copies:
                metrics["validation_resaved"] = _resaved_check(fitted, x_val, val_copies, val_y)
            model_path = artifacts_root / "models" / f"{key}.joblib"
            fitted_models[key] = fitted
            results.append(
                {
                    "feature_set": feature_set,
                    "model": model_name,
                    "key": key,
                    "cv_mean": float(search.cv_results_["mean_test_score"][search.best_index_]),
                    "cv_sd": float(search.cv_results_["std_test_score"][search.best_index_]),
                    **metrics,
                    "best_params": _jsonable(search.best_params_),
                    "feature_count": len(names),
                    "model_path": model_path.as_posix(),
                }
            )
            if checkpoints is not None:
                checkpoints.save(key, {"result": results[-1], "feature_names": names}, fitted)
                checkpoints.progress("checkpoint_saved", key)

    tie_order = tuple(training.get("primary_model_tie_order", _DEFAULT_MODEL_ORDER))
    frequency_results = [result for result in results if result["feature_set"] == "frequency"]
    tie_rank = {name: index for index, name in enumerate(tie_order)}
    primary = min(
        frequency_results,
        key=lambda result: (-result["validation_accuracy"], tie_rank[result["model"]]),
    )
    choice.update(
        {
            **provenance,
            "train_rows": int(len(train_frame)),
            "validation_rows": int(len(val_frame)),
            "train_ids_sha256": _digest_ids(train_frame["id"].astype(str).tolist()),
            "validation_ids_sha256": _digest_ids(val_frame["id"].astype(str).tolist()),
        }
    )
    primary_record = {
        "feature_set": "frequency",
        "model": primary["model"],
        "artifact_key": primary["key"],
        "selection_metric": "validation_accuracy",
        "validation_accuracy": primary["validation_accuracy"],
        "tie_rule": f"highest validation accuracy; ties follow {list(tie_order)}",
        **provenance,
    }
    versions = {
        "python": platform.python_version(),
        "scikit_learn": sklearn_version,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    run_record = {
        **provenance,
        "cv_folds": folds_count,
        "search_iterations_per_model": iterations,
        "scoring": scoring,
        "seed": seed,
        "cv_splits_sha256": cv_digest,
        "train_rows": int(len(train_frame)),
        "validation_rows": int(len(val_frame)),
        "feature_choice": choice,
        "primary_model": primary_record,
        "models": results,
        "versions": versions,
        "test_features_read": False,
        "training_profile": training.get("profile", "original"),
        "execution": {"search_workers": search_n_jobs, "xgb_search_workers":
                      search_workers(dict(training), device=device), "xgb_device": device,
                      "estimator_n_jobs": training["estimator_n_jobs"], "blas_threads": 1},
        "feature_importance": "descriptive only; not used for selection",
    }
    if copies:
        run_record["fitted_rows_with_copies"] = int(len(fit_y))
    if checkpoints is not None:
        run_record["checkpoint_contract_sha256"] = checkpoints.digest
        checkpoints.progress("finalizing")
    output_artifacts = checkpoints.root / "staging/artifacts" if checkpoints is not None else artifacts_root
    output_reports = checkpoints.root / "staging/reports" if checkpoints is not None else reports_root

    # Write results only after all six searches, calibrations, and validation
    # metrics completed successfully. Checkpoints remain separate from these
    # official outputs until publication; they are not freeze-ready artifacts.
    _write_json(output_artifacts / "feature_choice.json", choice)
    _write_json(output_artifacts / "primary_model.json", primary_record)
    _write_json(output_artifacts / "versions.json", versions)
    for key, model in fitted_models.items():
        if checkpoints is None:
            _write_model(output_artifacts / "models" / f"{key}.joblib", model)
        else:
            from aidetect.training_checkpoints import _atomic_copy
            _atomic_copy(checkpoints.root / f"{key}.joblib", output_artifacts / "models" / f"{key}.joblib")

    importance_paths: dict[str, dict[str, str]] = {}
    frequency_result_by_model = {
        result["model"]: fitted_models[result["key"]]
        for result in frequency_results
        if result["model"] in {"rf", "xgb"}
    }
    top_n = _positive_int(
        training.get("feature_importance_top_n"), "training.feature_importance_top_n"
    )
    figure_dpi = _positive_int(
        training.get("feature_importance_dpi"), "training.feature_importance_dpi"
    )
    for model_name, fitted in frequency_result_by_model.items():
        estimator = fitted.named_steps["classifier"]
        generated = _write_importance(output_reports, model_name,
            np.asarray(estimator.feature_importances_, dtype=np.float64), frequency_names, top_n, figure_dpi)
        importance_paths[model_name] = {
            kind: str(reports_root / Path(path).relative_to(output_reports))
            for kind, path in zip(("csv", "figure"), generated)
        }
    run_record["feature_importance_outputs"] = importance_paths
    _write_json(output_artifacts / "training_results.json", run_record)
    _write_json(output_reports / "phase_6_results.json", run_record)
    output_reports.mkdir(parents=True, exist_ok=True)
    (output_reports / "phase_6_results.md").write_text(
        f"Training profile: {training.get('profile', 'original')}; {folds_count} CV folds; "
        f"{iterations} search candidates per model.\n\n" + _format_results_markdown(results), encoding="utf-8"
    )
    if checkpoints is not None:
        for target in _phase6_output_paths(artifacts_root, reports_root):
            if target.is_relative_to(artifacts_root):
                source = output_artifacts / target.relative_to(artifacts_root)
            else:
                source = output_reports / target.relative_to(reports_root)
            checkpoints.publish(source, target)
        checkpoints.finish()
    return run_record


__all__ = [
    "assert_scaler_is_fold_local",
    "choose_frequency_features",
    "load_training_copies",
    "load_training_features",
    "make_frequency_matrix",
    "make_pipeline",
    "make_pixel_matrix",
    "make_stratified_folds",
    "run_phase6",
    "search_space",
]

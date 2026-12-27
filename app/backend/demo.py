"""Explicit supervisor-demo inference without research authorization.

These services are intentionally separate from the production lock-gated path.
``DevelopmentDemoService`` loads only the designated Phase 6 frequency SVM and
verifies its committed backup hash and metadata contract. ``DemoOnlyService`` loads
the model of a demo-only profile, which is not part of the study, and verifies it
against that profile's own record. Both label every response as a development demo
and never read test batches or create a freeze/evaluation artifact.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import ThreadpoolController  # installed with scikit-learn

from aidetect.features import feature_names
from aidetect.io_utils import config_hash, load_config, sha256_of_file
from app.backend.fast_features import FastFeatures
from app.backend.file_notes import note_weights, read_file_notes, with_notes
from app.backend.inference import InferenceService, _prepare_image, version_warnings
from app.backend.patches import cut_patches, patch_grid, patch_positions


DEMO_NOTICE = (
    "Development demonstration only. This is not an authorized Phase 7 "
    "research result."
)
_DEMO_ERRORS = (OSError, ValueError, KeyError, TypeError, ImportError,
                pickle.UnpicklingError, EOFError, AttributeError)


class DevelopmentDemoService(InferenceService):
    """Serve the explicitly designated Phase 6 model without a freeze lock."""

    def __init__(self, root: str | Path, settings: dict):
        if settings.get("demo_mode") is not True:
            raise ValueError("DevelopmentDemoService requires explicit demo_mode=true")
        model_value = settings.get("demo_model_path")
        expected_hash = settings.get("demo_model_sha256")
        if not isinstance(model_value, str) or not isinstance(expected_hash, str):
            raise ValueError("The demo model path and SHA-256 must be explicitly configured")
        super().__init__(root, settings)
        self.demo_model_path = (self.root / model_value).resolve()
        self.demo_model_sha256 = expected_hash.lower()
        if not self.demo_model_path.is_relative_to(self.root):
            raise ValueError("The demo model must be inside the project")

    def _files(self) -> list[Path]:
        """The settings, the model and the model's records: all files that decide about a picture."""
        artifacts = self.demo_model_path.parents[1]
        return [self.config_path, self.demo_model_path,
                *(artifacts / f"{name}.json" for name in ("feature_choice", "primary_model", "versions"))]

    def _bundle(self) -> tuple:
        """The checked settings and model. They are read again only after one of their files changed."""
        files = [path.stat() for path in self._files()]
        identity = [(file.st_mtime_ns, file.st_size) for file in files]
        with self._guard:
            if self._cache is None or self._cache[0] != identity:
                self._cache = None
                self._cache = (identity, *self._checked())
            return self._cache

    def _checked(self) -> tuple:
        cfg = load_config(self.config_path)
        artifacts = (self.root / cfg["paths"]["artifacts_root"]).resolve()
        expected_model = (artifacts / "models/frequency_svm.joblib").resolve()
        if self.demo_model_path != expected_model:
            raise ValueError("The demo model path must be the designated frequency_svm artifact")
        if sha256_of_file(self.demo_model_path).lower() != self.demo_model_sha256:
            raise ValueError("The designated demo model hash does not match the verified manifest")

        records = {
            name: json.loads((artifacts / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("feature_choice", "primary_model", "versions")
        }
        primary, choice = records["primary_model"], records["feature_choice"]
        digest = config_hash(cfg)
        if (primary.get("artifact_key") != "frequency_svm"
            or primary.get("feature_set") != "frequency"
            or primary.get("selection_metric") != "validation_accuracy"):
            raise ValueError("The demo requires the validation-selected frequency_svm")
        if any(record.get("config_sha256") != digest for record in (primary, choice)):
            raise ValueError("Demo metadata does not match the selected configuration")
        if choice.get("splits_sha256") != primary.get("splits_sha256"):
            raise ValueError("Demo metadata disagrees on the frozen split")
        model = joblib.load(self.demo_model_path)
        if getattr(model, "n_features_in_", None) != len(feature_names(cfg)):
            raise ValueError("The demo model feature count does not match the R2 feature contract")
        return cfg, choice, primary, model, version_warnings(records["versions"])

    def health(self) -> dict:
        result = super().health()
        result.update({
            "mode": "development_demo",
            "demo_mode": True,
            "research_authorized": False,
            "demo_notice": DEMO_NOTICE,
        })
        if result.get("ready"):
            result["message"] = DEMO_NOTICE
        return result

    def analyze(self, payload: bytes) -> dict:
        result = super().analyze(payload)
        # Feature-only results keep their own mode but still carry the demo label.
        result.setdefault("mode", "development_demo")
        result.update({
            "demo_mode": True,
            "research_authorized": False,
            "demo_notice": DEMO_NOTICE,
        })
        return result


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _are_names(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(map(_is_text, value)) and len(set(value)) == len(value)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and value > 0


def read_model_record(root: str | Path, config: str | Path) -> dict:
    """Read a demo-only profile's record; refuse one that is incomplete or made for other settings.

    The page takes everything it says about the model from this record, so a gap
    must stop the start instead of showing up as a wrong or empty sentence.
    """
    cfg = load_config(Path(root) / config)
    path = Path(root) / cfg["paths"]["artifacts_root"] / "model_record.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    learned, large = record.get("learned_from") or {}, record.get("large_image", {})
    fields = {
        "artifact_key": _is_text(record.get("artifact_key")),
        "model_sha256": _is_text(record.get("model_sha256")),
        "r0": _is_count(record.get("r0")),
        "k_mad": _is_count(record.get("k_mad")),
        "versions": isinstance(record.get("versions"), dict),
        "learned_from.ai_images": _is_count(learned.get("ai_images")),
        "learned_from.ai_tools": _are_names(learned.get("ai_tools")),
        "learned_from.real_photos": _is_count(learned.get("real_photos")),
        "learned_from.photo_sources": _are_names(learned.get("photo_sources")),
        "limits": _is_text(record.get("limits")),
        "large_image": large is None or (_is_count(large.get("side")) and _is_text(large.get("caution"))),
    }
    missing = [name for name, usable in fields.items() if not usable]
    if missing:
        raise ValueError(f"{path} has missing or unusable fields: {', '.join(missing)}")
    if record.get("config_sha256") != config_hash(cfg):
        raise ValueError(f"{path} was not made with the settings in {config}")
    return record


def _log_odds(classifier, rows: np.ndarray) -> np.ndarray:
    """Score of a fitted classifier: below 0 for real, above 0 for AI."""
    real, ai = np.clip(classifier.predict_proba(rows), 1e-7, None).T
    return np.log(ai / real)


def image_probability(model: dict, patches: np.ndarray, counts: list[int]) -> float:
    """AI probability of one image from the features of its patches.

    The model has three fitted parts. "patch" judges each patch alone. "image" judges the
    mean and the spread of all patches together. "vote" turns the mean patch score and the
    image score into one probability.
    """
    mean = np.average(patches, axis=0, weights=counts)
    spread = np.sqrt(np.average((patches - mean) ** 2, axis=0, weights=counts))
    scores = [np.average(_log_odds(model["patch"], patches), weights=counts),
              _log_odds(model["image"], np.concatenate([mean, spread])[None])[0]]
    return float(model["vote"].predict_proba(np.array([scores]))[0, 1])


class DemoOnlyService(DevelopmentDemoService):
    """Serve the model of a demo-only profile, described by its own record."""

    def __init__(self, root: str | Path, settings: dict):
        super().__init__(root, settings)
        self.record = read_model_record(self.root, self.config_path)

    def _files(self) -> list[Path]:
        return [self.config_path, self.demo_model_path]

    def _checked(self) -> tuple:
        cfg = load_config(self.config_path)
        if config_hash(cfg) != self.record["config_sha256"]:
            raise ValueError("The settings changed after the start")
        if sha256_of_file(self.demo_model_path).lower() != self.demo_model_sha256:
            raise ValueError("The demo model does not match its recorded hash")
        model, width = joblib.load(self.demo_model_path), len(feature_names(cfg))
        inputs = {name: getattr(part, "n_features_in_", None) for name, part in model.items()}
        if inputs != {"patch": width, "image": 2 * width, "vote": 2}:
            raise ValueError("The demo model has other parts or was trained on other features")
        self.note_weights = note_weights(cfg)
        self.features = FastFeatures(cfg, self.record["r0"], self.record["k_mad"])
        self.math_threads = ThreadpoolController()
        return cfg, self.record, self.record, model, version_warnings(self.record["versions"])

    def _measure(self, payload: bytes, cfg: dict, choice: dict, key: str,
                 model: dict) -> tuple[np.ndarray, np.ndarray, int, float]:
        """The centre patch and its features for the page, then class and AI probability from all patches."""
        counts, patches = cut_patches(payload, patch_positions(cfg), cfg["image_size"], patch_grid(cfg))
        with ThreadPoolExecutor() as pool:
            images = list(pool.map(lambda patch: _prepare_image(patch, cfg), patches))
            rows = np.stack(list(pool.map(self.features, images)))
        # Several threads for products this small cost three times the processor time and are slower.
        with self.math_threads.limit(limits=1, user_api="blas"):
            probability = image_probability(model, rows, counts)
        return images[0], rows[0], int(probability > 0.5), probability

    def analyze(self, payload: bytes) -> dict:
        """The picture's score, moved by a mark of an AI tool or camera data in the file."""
        result = super().analyze(payload)
        if result["ai_probability"] is None or self.note_weights is None:
            return result
        notes, picture = read_file_notes(payload), result["ai_probability"]
        probability = with_notes(picture, notes, self.note_weights)
        prediction = int(probability > 0.5)
        return {**result, "label": "AI-generated" if prediction else "Real", "prediction": prediction,
                "ai_probability": probability, "picture_probability": picture, "file_notes": notes}

    def _scope_note(self, cfg: dict) -> str:
        """The project's caution, naming what this model has learned instead of the study's dataset."""
        return (f"Model score for images from {len(self.record['learned_from']['ai_tools'])} AI tools; not proof "
                "of authenticity; may be wrong on other generators, screenshots or compressed images. "
                f"Analysis uses {len(patch_positions(cfg))} uniformly encoded fixed patches.")

    def _large_image_rule(self) -> tuple[int, str] | None:
        rule = self.record["large_image"]
        return (rule["side"], rule["caution"]) if rule else None

    def health(self) -> dict:
        return {**super().health(), "learned_from": self.record["learned_from"], "limits": self.record["limits"]}


__all__ = ["DEMO_NOTICE", "DemoOnlyService", "DevelopmentDemoService", "read_model_record"]

"""Run the explicitly labelled supervisor development demonstration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aidetect.io_utils import load_config
from app.backend.demo import DevelopmentDemoService
from app.backend.main import create_app


DEFAULT_PROFILE = "r2_blocks"
PROFILES = {  # name: research config, recorded hashes of that training run
    "r2_blocks": ("config_r2_blocks.yaml", "reports/r2_blocks/model_hashes.json"),
    "r2_fast_rf_t4": ("config_r2_fast_rf_t4.yaml", "reports/phase_6_fast_rf_t4_backup_hashes.json"),
}


def demo_settings(profile: str = DEFAULT_PROFILE) -> dict:
    """App settings that select one profile's frequency SVM and its recorded hash."""
    config, manifest = PROFILES[profile]
    artifacts = load_config(ROOT / config)["paths"]["artifacts_root"]
    hashes = json.loads((ROOT / manifest).read_text(encoding="utf-8"))
    return {
        **load_config(ROOT / "app/backend/settings.yaml"),
        "research_config": config,
        "demo_mode": True,
        "demo_model_path": f"{artifacts}/models/frequency_svm.joblib",
        "demo_model_sha256": hashes["artifacts/models/frequency_svm.joblib"],
    }


def build_demo_app(lan_host: str | None = None, profile: str = DEFAULT_PROFILE):
    settings = demo_settings(profile)
    service = DevelopmentDemoService(ROOT, settings)
    return create_app(ROOT, service=service, settings=settings, lan_host=lan_host)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the labelled SpectraCheck development demo")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to serve; use this computer's network address to open the demo from a phone",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE,
                        help="training run whose model is shown; r2_fast_rf_t4 is the earlier one")
    args = parser.parse_args()
    app = build_demo_app(lan_host=args.host, profile=args.profile)
    model = ROOT / demo_settings(args.profile)["demo_model_path"]
    if not model.is_file():
        print(f"No model file at {model}\nThe page will show measurements but no prediction. "
              "See app/README.md for where to get the file.", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

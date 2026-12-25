"""usage: two_pythons.py <project> <out.npy>   Scores 60 outside images with the final model through the app's code."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import sys, warnings, platform; from pathlib import Path; import numpy as np
P = Path(sys.argv[1]); sys.path[:0] = [str(P / "src"), str(P)]
from aidetect.io_utils import load_config, sha256_of_file
from app.backend.demo import DevelopmentDemoService
M = "artifacts/r2_blocks/models/frequency_svm.joblib"
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    s = DevelopmentDemoService(P, {**load_config(P / "app/backend/settings.yaml"), "research_config": "config_r2_blocks.yaml", "demo_mode": True, "demo_model_path": M, "demo_model_sha256": sha256_of_file(P / M)})
    F = Path("/tmp/claude-0/s/794284144744/scratchpad/ds/fresh"); out = [s.analyze(p.read_bytes()) for d in ("coco", "diffusiondb", "docci") for p in sorted((F / d).iterdir())[20:40]]
np.save(sys.argv[2], [o["ai_probability"] for o in out]); print(platform.python_version(), len(out), "images; app warnings:", {str(x) for o in out for x in o.get("warnings", [])}, "python warnings:", {str(x.message)[:90] for x in w})

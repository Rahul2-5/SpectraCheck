#!/bin/bash
# The recorded profile through the changed code, from the images. Stops after the frequency SVM.
S=/tmp/claude-0/s/794284144744/scratchpad; export PYTHONPATH=$S/run/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=$S/tmp
rm -rf $S/oldrun; mkdir -p $S/oldrun; cp -r $S/run/{src,scripts,requirements.txt,artifacts} $S/oldrun/; cd $S/oldrun
$S/venv/bin/python - <<'PY'
import yaml
from pathlib import Path
R = Path("/tmp/claude-0/s/794284144744/scratchpad")
for name in ("config_r2.yaml", "config_r2_fast_rf_t4.yaml"):
    c = yaml.safe_load((R / "run" / name).read_text())
    if name != "config_r2.yaml":  # the recorded settings; only the GPU option and the output folder differ
        c["training"]["search_space"]["xgb_fixed"]["device"] = "cpu"; c["training"]["search_n_jobs"] = 1
        c["paths"].update(artifacts_root="out/artifacts", reports_root="out/reports")
    Path(name).write_text(yaml.safe_dump(c) if name != "config_r2.yaml" else (R / "run" / name).read_text())
PY
mkdir -p out/artifacts; cp artifacts/r2/splits.sha256 artifacts/r2/splits.json out/artifacts/
for s in train val; do $S/venv/bin/python scripts/extract_features.py --config config_r2.yaml --split $s > $s.json || exit 1; done
$S/venv/bin/python -u scripts/train_models.py --config config_r2_fast_rf_t4.yaml --checkpoint-dir $S/oldrun/ck > train.log 2>&1 & p=$!
until [ -f ck/frequency_svm.json ] || ! kill -0 $p 2>/dev/null; do sleep 2; done; sleep 1; kill $p 2>/dev/null; wait $p 2>/dev/null
$S/venv/bin/python - <<'PY'
import json
r = json.load(open("ck/frequency_svm.json"))["payload"]["result"]; c = json.load(open("ck/feature_choice.json"))["payload"]
rec = next(m for m in json.load(open("/home/user/SpectraCheck/reports/r2_fast_rf_t4/phase_6_results.json"))["models"] if m["key"] == "frequency_svm")
print("choice", c["r0"], c["k_mad"]); print("rebuilt :", {k: r[k] for k in ("cv_mean", "cv_sd", "validation_accuracy", "validation_roc_auc", "validation_brier_score")}, r["best_params"]); print("recorded:", {k: rec[k] for k in ("cv_mean", "cv_sd", "validation_accuracy", "validation_roc_auc", "validation_brier_score")}, rec["best_params"]); print("extra keys:", set(r) - set(rec))
PY

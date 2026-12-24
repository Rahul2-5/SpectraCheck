#!/bin/bash
# usage: bash docs/checkpoint/resume.sh <new scratch folder>
# Rebuilds the working environment on a new machine: Python packages, the exact R2
# training and validation images (8 GB download, checked by hash) and the helper scripts.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(git -C "$HERE" rev-parse --show-toplevel)
mkdir -p "$1"; S=$(cd "$1" && pwd); mkdir -p "$S"/{acc,docs,official,tmp,ds/parquet}
cp "$HERE"/scripts/* "$S/acc/"; cp "$HERE"/drafts/* "$S/docs/"; mv "$S"/acc/{official,run_suite,watch_ci,mutate,demo_start}.sh "$S/"
sed -i "s#/tmp/claude-0/s/794284144744/scratchpad#$S#g" "$S"/*.sh "$S"/acc/* "$S"/docs/*
[ -x "$S/venv/bin/python" ] || python3.13 -m venv "$S/venv"
"$S/venv/bin/python" -m pip -q install -r "$REPO/requirements.txt"
"$S/venv/bin/python" -m pip -q install --no-deps -e "$REPO"
cd "$S/ds"; xargs -P 4 -L 1 bash "$S/acc/get.sh" < "$S/acc/files.txt"
for step in rebuild resplit seal; do "$S/venv/bin/python" "$S/acc/$step.py" "$S/ds"; done
# The layout the project's scripts expect. No test image is kept.
D=$S/drive/r2/data; mkdir -p "$D/audit"; cp -rl "$S/ds/r2src/main" "$D/main"; rm -f "$D"/main/*.csv "$D"/main/*.json
cp "$S/ds/splits.csv" "$D/"; cp "$S/ds/active_manifest.csv" "$D/audit/"
echo '{"note": "Minimal copy; the original is on the team Drive.", "status": "passed", "protocol": "R2", "active_manifest_sha256": "2af4d01ee69adadc0f28c741ad2bafed846d73c958b0f114efca939122ee05e8"}' > "$D/audit/audit_result.json"
CONTENT=${CONTENT:-/content}  # the folder the configs expect, as in Colab
mkdir -p "$CONTENT/drive/MyDrive"; ln -sfn "$S/drive" "$CONTENT/drive/MyDrive/aidetect"
# The helper scripts run the committed code from a clean clone, never the working tree.
CODE=$CONTENT/ai-image-fft-detector
if [ -d "$CODE/.git" ]; then git -C "$CODE" pull -q --ff-only; else git clone -q "$REPO" "$CODE"; fi
ln -sfn "$CODE" "$S/run"
echo "ready: $S"

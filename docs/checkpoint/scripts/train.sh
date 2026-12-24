#!/bin/bash
# Waits for the extraction started by official.sh, then trains with the committed script from a clean checkout.
S=/tmp/claude-0/s/794284144744/scratchpad; log=$S/official
until [ -f $log/extract_end.txt ]; do kill -0 $1 2>/dev/null || { echo "extraction stopped early"; exit 3; }; sleep 1; done
cd /content/ai-image-fft-detector || exit 1; export PYTHONPATH=$PWD/src PYTHONDONTWRITEBYTECODE=1 TMPDIR=$S/tmp; unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS
$S/venv/bin/python -c "import aidetect; print(aidetect.__file__)" > $log/where_train.txt; date -u +%FT%TZ > $log/train_start.txt
$S/venv/bin/python -u scripts/train_models.py --config config_r2_blocks.yaml --checkpoint-dir /content/drive/MyDrive/aidetect/r2_blocks/phase6_checkpoints > $log/train.log 2>&1
r=$?; date -u +%FT%TZ > $log/train_end.txt; echo "training exit code $r"; exit $r

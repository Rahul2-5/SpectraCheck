#!/bin/bash
# Features, then all six models, with the committed scripts from the clean clone. Never runs --split test.
S=/tmp/claude-0/s/794284144744/scratchpad; R=/content/ai-image-fft-detector; log=$S/official; mkdir -p $log; cd $R || exit 1
[ -z "$(git status --porcelain)" ] || { echo "the clone is not clean"; exit 1; }
git rev-parse --short HEAD > $log/commit.txt; export PYTHONPATH=$R/src PYTHONDONTWRITEBYTECODE=1 TMPDIR=$S/tmp; py=$S/venv/bin/python
$py -c "import aidetect; print(aidetect.__file__)" > $log/where.txt
date -u +%FT%TZ > $log/extract_start.txt; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$py scripts/extract_features.py --config config_r2_blocks.yaml --split train --workers 3 > $log/extract_train.json 2> $log/extract_train.err & a=$!
$py scripts/extract_features.py --config config_r2_blocks.yaml --split val --workers 1 > $log/extract_val.json 2> $log/extract_val.err & b=$!
wait $a || { echo "train extraction failed"; exit 2; }; wait $b || { echo "val extraction failed"; exit 3; }
date -u +%FT%TZ > $log/extract_end.txt; unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS
date -u +%FT%TZ > $log/train_start.txt
$py -u scripts/train_models.py --config config_r2_blocks.yaml --checkpoint-dir /content/drive/MyDrive/aidetect/r2_blocks/phase6_checkpoints > $log/train.log 2>&1
r=$?; date -u +%FT%TZ > $log/train_end.txt; echo "training exit code $r"; exit $r

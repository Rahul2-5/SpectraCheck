#!/bin/bash
# The committed scripts, run exactly as documented for Colab. Never runs --split test.
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S/run || exit 1
export PYTHONPATH=$S/run/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=$S/tmp
py=$S/venv/bin/python; log=$S/official; mkdir -p $log
$py -c "import aidetect; print(aidetect.__file__)" > $log/where.txt
date -u +%FT%TZ > $log/extract_start.txt
$py scripts/extract_features.py --config config_r2_blocks.yaml --split train --workers 2 > $log/extract_train.json 2> $log/extract_train.err & a=$!
$py scripts/extract_features.py --config config_r2_blocks.yaml --split val --workers 2 > $log/extract_val.json 2> $log/extract_val.err & b=$!
wait $a || exit 2; wait $b || exit 3
date -u +%FT%TZ > $log/extract_end.txt
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS
$py -u scripts/train_models.py --config config_r2_blocks.yaml --checkpoint-dir /content/drive/MyDrive/aidetect/r2_blocks/phase6_checkpoints > $log/train.log 2>&1
r=$?; date -u +%FT%TZ > $log/train_end.txt; echo "training exit code $r"; exit $r

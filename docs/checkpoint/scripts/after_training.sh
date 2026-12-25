#!/bin/bash
# usage: after_training.sh   Publishes the finished run into the test copy of the app, then runs the final checks there.
S=/tmp/claude-0/s/794284144744/scratchpad; RUN=/content/ai-image-fft-detector; D=$S/demo2; set -e
[ -s $S/official2/train_end.txt ] && [ "$(ls $RUN/artifacts/r2_blocks/models/*.joblib | wc -l)" = 6 ]
cmp $RUN/artifacts/r2_blocks/models/frequency_svm.joblib $S/drive/r2_blocks/phase6_checkpoints/frequency_svm.joblib
mkdir -p $D/artifacts/r2_blocks/models $D/reports/r2_blocks; cp $RUN/artifacts/r2_blocks/*.json $RUN/artifacts/r2_blocks/*.sha256 $D/artifacts/r2_blocks/; cp $RUN/artifacts/r2_blocks/models/frequency_svm.joblib $D/artifacts/r2_blocks/models/
cp -r $RUN/reports/r2_blocks/* $D/reports/r2_blocks/
$S/venv/bin/python $S/acc/final_checks.py $D config_r2_blocks.yaml $S/final2/final_checks.json

#!/bin/bash
# After training: put the records into the project, then run the validation checks and both test suites at the same time.
S=/tmp/claude-0/s/794284144744/scratchpad; R=/home/user/SpectraCheck; RUN=/content/ai-image-fft-detector; set -e
grep -q "training exit code 0" /tmp/claude-0/-home-user-SpectraCheck/e68ad149-01c0-5ec9-87c5-f3ae8c424b84/tasks/byjjuq4fd.output; [ -s $S/official2/train_end.txt ]; ! pgrep -f train_models.py >/dev/null
[ -z "$(git -C $R status --porcelain)" ]; [ -z "$(git -C $RUN status --porcelain | grep -v 'artifacts/r2_blocks\|reports/r2_blocks')" ]
cd $R; git apply docs/checkpoint/demo_profiles.patch; $S/venv/bin/python $S/docs/publish.py
mkdir -p artifacts/r2_blocks/models; cp $RUN/artifacts/r2_blocks/models/frequency_svm.joblib artifacts/r2_blocks/models/; git status --short

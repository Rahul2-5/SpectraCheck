#!/bin/bash
# usage: run_suite.sh <venv> <checkout> <outdir>   (whole suite, four independent parts)
cd "$2" || exit 1; rm -rf "$3"; mkdir -p "$3"
P1="tests/test_train.py tests/test_fast_rf_migration.py"
P2="tests/test_freeze_evaluate.py tests/test_phase7_wiring.py tests/test_stats_tests.py tests/test_app_api.py tests/test_preprocess.py"
P3="tests/test_pipeline_end_to_end.py tests/test_r2.py tests/test_features.py tests/test_pixel_baseline.py tests/test_blocks_profile.py tests/test_block_spectrum.py tests/test_resaved_copies.py"
REST=$(for f in tests/test_*.py; do case " $P1 $P2 $P3 " in *" $f "*) ;; *) echo $f;; esac; done)
i=0; for part in "$P1" "$P2" "$P3" "$REST"; do i=$((i+1)); OMP_NUM_THREADS=1 timeout 280 "$1/bin/python" -m pytest -q -p no:cacheprovider --basetemp "$3/t$i" $part > "$3/$i.txt" 2>&1 & done; wait
for i in 1 2 3 4; do echo "$(basename $1) part $i: $(tail -1 "$3/$i.txt")"; grep -E "^(FAILED|ERROR|SKIPPED)" "$3/$i.txt" | cut -c1-160; done

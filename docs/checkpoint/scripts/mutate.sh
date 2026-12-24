#!/bin/bash
# usage: mutate.sh <n> <file> <old> <new>  : one planted mistake in its own copy; the new tests must fail
S=/tmp/claude-0/s/794284144744/scratchpad; d=$S/tmp/mut$1; rm -rf $d; mkdir -p $d
cd /home/user/SpectraCheck && cp -r src scripts tests app artifacts reports config*.yaml requirements.txt pyproject.toml $d/ 2>/dev/null
cd $d && python3 - "$2" "$3" "$4" <<'PY' || exit 1
import sys; from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text(); assert s.count(sys.argv[2]) == 1, ("not unique", s.count(sys.argv[2]), sys.argv[2]); p.write_text(s.replace(sys.argv[2], sys.argv[3]))
PY
PYTHONPATH=$d/src timeout 200 $S/venv/bin/python -m pytest -q -x -p no:cacheprovider --basetemp $d/t tests/test_block_spectrum.py tests/test_resaved_copies.py tests/test_blocks_profile.py > $d/out.txt 2>&1
r=$?; echo "$1 $([ $r -ne 0 ] && echo caught || echo MISSED) | $2: $3 -> $4 | $(grep -m1 -E '^(FAILED|ERROR)' $d/out.txt | cut -c1-120)"; rm -rf $d

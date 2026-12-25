#!/bin/bash
# usage: fresh_clone.sh <port>   Does what a user would do: get the branch from GitHub, add the model file, build the page, start the demo.
S=/tmp/claude-0/s/794284144744/scratchpad; C=$S/clone_check; set -e; rm -rf $C
git clone -q --depth 1 --branch claude/keen-albattani-vb2pfr "$(git -C /home/user/SpectraCheck remote get-url origin)" $C; cd $C; echo "commit $(git rev-parse --short HEAD)"
python3 -m zipfile -e $S/spectracheck_demo_model.zip . && ls -la artifacts/r2_blocks/models
(cd app/frontend && npm ci --silent --no-audit --no-fund >/dev/null && npm run build 2>&1 | tail -2); [ -z "$(git status --porcelain)" ] && echo "clone stays clean"
PYTHONPATH=$C/src PYTHONDONTWRITEBYTECODE=1 exec $S/venv/bin/python scripts/run_demo.py --port $1

#!/bin/bash
# usage: demo_start.sh <port> [profile]   Starts the project's own demo launcher from the test folder.
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S/demo; PYTHONPATH=$S/demo/src PYTHONDONTWRITEBYTECODE=1 exec $S/venv/bin/python scripts/run_demo.py --port $1 ${2:+--profile $2} > $S/demo_$1.log 2>&1

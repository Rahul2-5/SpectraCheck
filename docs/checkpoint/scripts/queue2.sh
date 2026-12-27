#!/bin/bash
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S; export MALLOC_ARENA_MAX=2
nice -n 4 $S/venv/bin/python -W ignore v6/stream.py disk:reddit:train 1 > v6/q_reddit.log 2>&1

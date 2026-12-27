#!/bin/bash
# usage: qa.sh "JOB PROCS LOADS LOG" ...   one after the other
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S; export MALLOC_ARENA_MAX=2
for j in "$@"; do set -- $j; nice -n 5 $S/venv/bin/python -W ignore v6/stream.py $1 $2 $3 >> v6/$4.log 2>&1; done

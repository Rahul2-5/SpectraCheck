#!/bin/bash
# after queue3: large AI pictures, then the version "posted" of the pictures from earlier rounds
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S; export MALLOC_ARENA_MAX=2
while [ -d /proc/$1 ]; do sleep 3; done
P="nice -n 5 $S/venv/bin/python -W ignore v6/stream.py"
$P gs 2 3 > v6/gs.log 2>&1
$P disk:all5:posted 3 > v6/q_all5.log 2>&1
$P disk:trial5:posted 3 > v6/q_trial5.log 2>&1
echo finished >> v6/q_trial5.log

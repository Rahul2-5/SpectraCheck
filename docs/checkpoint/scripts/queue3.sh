#!/bin/bash
# after the first queues: the rest of the new pictures, then the posted version of the older ones
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S; export MALLOC_ARENA_MAX=2
while [ -d /proc/$1 ]; do sleep 3; done
P="nice -n 5 $S/venv/bin/python -W ignore v6/stream.py"
$P cfs 2 3 > v6/cfs.log 2>&1
$P cc 2 3 > v6/cc.log 2>&1
$P spaq 2 1 > v6/spaq.log 2>&1

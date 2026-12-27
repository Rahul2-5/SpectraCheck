#!/bin/bash
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S; export MALLOC_ARENA_MAX=2
P="nice -n 4 $S/venv/bin/python -W ignore v6/stream.py"
$P disk:choose:check 2 > v6/q_choose.log 2>&1; $P disk:vchoose:check 2 > v6/q_vchoose.log 2>&1
$P disk:graphics:train 2 > v6/q_graphics.log 2>&1; $P disk:video:train 2 > v6/q_video.log 2>&1
echo finished >> v6/q_video.log

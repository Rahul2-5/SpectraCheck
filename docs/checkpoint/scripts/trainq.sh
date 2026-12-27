#!/bin/bash
# usage: trainq.sh   Trains one after the other what is written in v6/trainq.txt, one line per model: arguments of fit.py. Lines can be added while it runs.
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S; Q=$S/v6/trainq.txt; n=0
while pgrep -f "fit.py trial1w" > /dev/null; do sleep 3; done
while true; do n=$((n+1)); l=$(sed -n "${n}p" $Q); [ -n "$l" ] || { n=$((n-1)); sleep 5; [ -e $S/v6/trainq.stop ] && exit 0; continue; }; name=${l%% *}; eval "nice -n 1 $S/venv/bin/python -W ignore v6/fit.py $l" > v6/m/$name.log 2>&1; echo "$(date +%T) $name $(tail -n 1 v6/m/$name.log | cut -c1-120)" >> v6/trainq.done; done

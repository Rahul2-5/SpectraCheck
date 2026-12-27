#!/bin/bash
# usage: labq.sh DATA LIST   Runs lab.py fit for every line of v6/n/LIST.txt (name and options), one after the other. Lines can be added while it runs; "stop" ends it.
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S; n=0
while true; do n=$((n+1)); l=$(sed -n "${n}p" v6/n/$2.txt); [ -n "$l" ] || { n=$((n-1)); sleep 2; continue; }; [ "$l" = stop ] && exit 0; name=${l%% *}; nice -n 1 $S/venv/bin/python -W ignore v6/lab.py fit $1 $l > v6/n/$name.log 2>&1; echo "$(date +%T) $name $(tail -n 1 v6/n/$name.log | cut -c1-100)" >> v6/n/done.txt; done

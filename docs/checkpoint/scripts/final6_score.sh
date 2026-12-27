#!/bin/bash
# usage: final6_score.sh   One run of the final sample through three demos: the new model (v6/now6), the present one of the branch (v6/now5) and the one on main (v4/old).
S=/tmp/claude-0/s/794284144744/scratchpad; P=$S/venv/bin/python; set -e
sha256sum -c $S/v6/idx/final6/index.sha256 || { echo "the sample was changed"; exit 1; }
for k in new present main; do [ ! -e $S/v6/final6_$k.csv ] || { echo "already scored: $k"; exit 1; }; done
one() { cd $1 && TMPDIR=$S/tmp taskset -c $3 nice -n 1 $P -W ignore docs/newer_tools_study/scripts/check.py newer_tools $S/v6/final6_$2.csv $S/v6/idx/final6 > $S/v6/final6_$2.log 2>&1; }
one $S/v6/now6 new 0,1 & one $S/v6/now5 present 2 & one $S/v4/old main 3 & wait
for k in new present main; do tail -n 1 $S/v6/final6_$k.log; ls -la $S/v6/final6_$k.csv; done; echo scored

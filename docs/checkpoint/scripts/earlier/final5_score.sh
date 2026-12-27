#!/bin/bash
# usage: final_score.sh CHOSEN.joblib   One run of the final sample through both demos: the current model (v4/old) and the chosen one (v4/now).
S=/tmp/claude-0/s/794284144744/scratchpad; P=$S/venv/bin/python; set -e
[ ! -e $S/v4/final5_new.csv ] || { echo "already scored"; exit 1; }
cp $1 $S/v4/now5/artifacts/newer_tools/models/frequency_model.joblib
$P - <<PY
import json,hashlib,re
p="$S/v4/now5/artifacts/newer_tools/model_record.json"; r=json.load(open(p)); r["model_sha256"]=hashlib.sha256(open("$1","rb").read()).hexdigest(); json.dump(r,open(p,"w"),indent=2); print(r["model_sha256"])
PY
cd $S/v4/now5 && taskset -c 0,1 $P -W ignore docs/newer_tools_study/scripts/check.py newer_tools $S/v4/final5_new.csv $S/v4/idx/final5 > $S/v4/final5_new.log 2>&1 &
cd $S/v4/old && taskset -c 2,3 $P -W ignore docs/newer_tools_study/scripts/check.py newer_tools $S/v4/final5_old.csv $S/v4/idx/final5 > $S/v4/final5_old.log 2>&1 &
wait; echo scored

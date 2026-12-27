#!/bin/bash
# usage: edited_train.sh PROCESSES   The version "edited" for a random part of the training pictures on disk (units of 40 pictures).
S=/tmp/claude-0/s/794284144744/scratchpad; cd $S; export RECIPE=$S/v6/now6/docs/newer_tools_study/scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for j in reddit:100 all5d:220 graphics:200 video:100 new_a:110 coco:100 g_train:100 trial5:100; do UNITS=${j#*:} $S/venv/bin/python -W ignore v6/stream.py disk:${j%:*}:edited $1 2 >> v6/q_edited.log 2>&1; done
echo "all done $(date +%T)" >> v6/q_edited.log

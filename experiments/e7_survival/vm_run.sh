#!/bin/bash
cd ~/cap/experiments/e7_survival
PY=~/cap/.venv/bin/python
($PY e7.py tune lh_glm,cox,lh_mlp && $PY e7.py final lh_glm,cox,lh_mlp && echo STAGE1_DONE) > logs/run_stage1.log 2>&1 &
($PY e7.py tune lh_tabseq && $PY e7.py final lh_tabseq && echo STAGE2_DONE) > logs/run_stage2.log 2>&1 &
wait
echo ALL_DONE > logs/ALL_DONE

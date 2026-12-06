#!/bin/bash
cd ~/work/experiments/e5_ssl_pretraining
R=~/work/run.sh
PY="env PYTHONPATH=$HOME/work/src $HOME/work/.venv/bin/python"
log() { echo "[$(date +%H:%M:%S)] $*"; }
while pgrep -f "jobs_pre" > /dev/null; do sleep 15; done
log "pre grid done: $(ls runs/*.json | wc -l) results"
$PY analyze.py select
$R jobs --stage refit; $R jobs --stage labeff
until grep -q "pretrain strict done" logs/pretrain_strict.log 2>/dev/null; do sleep 15; done
$R jobs --stage strict
for i in 5 6 7; do setsid nohup $R worker --jobs jobs_strict.json,jobs_refit.json,jobs_labeff.json --worker $i > logs/w_final_$i.log 2>&1 < /dev/null & done
log "final queue started"
while pgrep -f "jobs_strict" > /dev/null; do sleep 15; done
log "ALL_DONE $(ls runs/*.json | wc -l) results"

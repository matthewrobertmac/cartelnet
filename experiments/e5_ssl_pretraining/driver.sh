#!/bin/bash
# Orchestrates the fine-tuning stages on the VM (run from the experiment directory).
cd ~/work/experiments/e5_ssl_pretraining
R=~/work/run.sh
PY="env PYTHONPATH=$HOME/work/src $HOME/work/.venv/bin/python"
nres() { ls runs/*.json 2>/dev/null | wc -l; }
log() { echo "[$(date +%H:%M:%S)] $*"; }
until grep -q "pretrain main done" logs/pretrain_main.log; do sleep 15; done
$R jobs --stage pre
for i in 2 3; do setsid nohup $R worker --jobs jobs_pre.json --worker $i > logs/w_pre_$i.log 2>&1 < /dev/null & done
log "pre workers started"
while pgrep -f "jobs_scratch" > /dev/null; do sleep 15; done
setsid nohup $R worker --jobs jobs_pre.json --worker 4 > logs/w_pre_4.log 2>&1 < /dev/null &
log "scratch done; third pre worker"
while pgrep -f "jobs_pre" > /dev/null; do sleep 15; done
log "pre grid done: $(nres) results"
$PY analyze.py select
until grep -q "pretrain strict done" logs/pretrain_strict.log 2>/dev/null; do sleep 15; done
$R jobs --stage strict; $R jobs --stage labeff
for i in 5 6 7; do setsid nohup $R worker --jobs jobs_strict.json,jobs_labeff.json --worker $i > logs/w_sl_$i.log 2>&1 < /dev/null & done
log "strict+labeff started"
while pgrep -f "jobs_strict" > /dev/null; do sleep 15; done
$PY analyze.py select
$R jobs --stage refit
for i in 8 9 10; do setsid nohup $R worker --jobs jobs_refit.json --worker $i > logs/w_refit_$i.log 2>&1 < /dev/null & done
log "refit started"
while pgrep -f "jobs_refit" > /dev/null; do sleep 15; done
log "ALL_DONE $(nres) results"

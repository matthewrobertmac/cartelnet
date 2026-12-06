#!/bin/bash
cd ~/work/experiments/e5_ssl_pretraining
until grep -q "pretrain main done" logs/pretrain_main.log; do sleep 10; done
~/work/run.sh pretrain --variant strict --minutes 18 > logs/pretrain_strict.log 2>&1

#!/bin/bash
# wait for a TGN run to finish, then score each epoch's snapshot with the firm head on validation
cd ~/e3; tag=$1
until grep -q '"done": true' out/$tag/train_log.jsonl 2>/dev/null; do sleep 20; done
CAPSTONE_ROOT=/home/taras/cap ~/.venv/bin/python head.py select $(ls out/$tag/snap_ep*.npz | sort -V) > logs/select_$tag.log 2>&1

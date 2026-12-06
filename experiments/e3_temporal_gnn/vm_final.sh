#!/bin/bash
# usage: vm_final.sh <tag> <epoch> <extra tgn args for the traj pass, e.g. "--K 20">
cd ~/e3; tag=$1; ep=$2; shift 2
CAPSTONE_ROOT=/home/taras/cap ~/.venv/bin/python head.py final out/$tag/snap_ep$ep.npz out/head > logs/final_head.log 2>&1
if [ ! -f out/$tag/traj_ep$ep.npz ]; then
  ~/.venv/bin/python tgn.py --tag $tag --load out/$tag/model_ep$ep.pt --track data/track.npy "$@" > logs/traj_pass.log 2>&1
  mv out/$tag/traj_loaded.npz out/traj.npz
else
  cp out/$tag/traj_ep$ep.npz out/traj.npz
fi
echo FINAL_DONE >> logs/final_head.log

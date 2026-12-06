#!/bin/bash
set -x
sudo apt-get update -q && sudo apt-get install -y -q python3.12-venv
mkdir -p ~/e4/data && cd ~/e4
B=gs://prozorro-nn-zorro-493007-results/capstone_bundle_2026-11-19
gcloud storage cp $B/bids.parquet $B/lot_screens.parquet $B/identity_pairs.parquet $B/amcu_decisions_v35.parquet data/
python3 -m venv .venv && .venv/bin/pip install -q torch==2.14.0 numpy pandas pyarrow scikit-learn scipy pyyaml duckdb lightgbm matplotlib
.venv/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
echo SETUP_DONE

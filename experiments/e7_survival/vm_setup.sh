#!/bin/bash
set -x
cd ~
(sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-venv) >/dev/null 2>&1
mkdir -p cap && cd cap
gsutil -q cp gs://prozorro-nn-zorro-493007-results/capstone_bundle_2026-11-19/code_features.tgz . && tar xzf code_features.tgz && ls
python3 -m venv .venv && .venv/bin/pip install -q torch==2.14.0 numpy pandas pyarrow scikit-learn scipy pyyaml duckdb python-igraph leidenalg lifelines matplotlib || .venv/bin/pip install -q torch numpy pandas pyarrow scikit-learn scipy pyyaml duckdb python-igraph leidenalg lifelines matplotlib
.venv/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
nvidia-smi | head -15
echo SETUP_DONE

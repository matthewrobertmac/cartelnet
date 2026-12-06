#!/bin/bash
set -x
cd ~
mkdir -p work && cd work
gsutil -q cp gs://prozorro-nn-zorro-493007-results/capstone_bundle_2026-11-19/code_features.tgz . && tar xzf code_features.tgz && echo EXTRACTED
python3 -m venv .venv || (sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-venv && python3 -m venv .venv)
.venv/bin/pip install -q torch==2.14.0 torch-geometric==2.8.0.post1 numpy pandas pyarrow scikit-learn scipy pyyaml duckdb python-igraph leidenalg matplotlib
.venv/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
echo SETUP_DONE

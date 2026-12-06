#!/usr/bin/env bash
# One disposable GPU VM for the deep-learning stages (tune + final). Everything else runs locally.
#
#   cloud/gcp.sh up       create the VM (labelled purpose=dl-capstone, created-by=claude)
#   cloud/gcp.sh push     copy code + derived features (identity fields already salted-hashed upstream)
#   cloud/gcp.sh run      install the venv (first time) and start two GPU queues under nohup
#   cloud/gcp.sh status   tail both queue logs + GPU usage
#   cloud/gcp.sh pull     copy outputs/ back (scores, tables, models, logs, tuning/final json)
#   cloud/gcp.sh down     delete the VM and its boot disk
set -euo pipefail
PROJECT="${PROJECT:-zorro-493007}"
ZONE="${ZONE:-$(cut -d" " -f1 "$(dirname "$0")/zone.txt" 2>/dev/null || echo us-east1-b)}"
VM="${VM:-dl-capstone-run}"
MACHINE="${MACHINE:-g2-standard-16}"          # 16 vCPU, 64 GB RAM, 1x NVIDIA L4 (24 GB)
IMAGE_FAMILY="${IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
G="gcloud --project $PROJECT"
SSH="$G compute ssh $VM --zone $ZONE --command"

case "${1:-}" in
up)
  $G compute instances create "$VM" --zone "$ZONE" --machine-type "$MACHINE" \
    --accelerator type=${ACCEL:-nvidia-l4},count=1 --maintenance-policy TERMINATE \
    --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release \
    --boot-disk-size 100GB --boot-disk-type pd-ssd --boot-disk-auto-delete \
    --metadata install-nvidia-driver=True \
    --labels purpose=dl-capstone,created-by=claude,owner=mmacfarlane
  ;;
push)
  tar -C "$HERE" -czf /tmp/capstone_push.tgz src config.yaml cloud data/features
  $G compute scp /tmp/capstone_push.tgz "$VM":~/ --zone "$ZONE"
  $SSH "mkdir -p ~/cap && tar -C ~/cap -xzf ~/capstone_push.tgz && rm ~/capstone_push.tgz && ls ~/cap"
  ;;
run)
  $SSH "set -e; cd ~/cap
        python3 -c 'import ensurepip' 2>/dev/null || (sudo apt-get -qq update >/dev/null && sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y python3.12-venv >/dev/null)
        if [ ! -x .venv/bin/pip ]; then rm -rf .venv; python3 -m venv .venv; .venv/bin/pip -q install -U pip
          .venv/bin/pip -q install torch==2.14.0 torch-geometric==2.8.0.post1 numpy==2.5.3 pandas==3.0.6 pyarrow==25.0.1 \
             scikit-learn==1.9.1 scipy==1.18.1 pyyaml duckdb==1.5.5 python-igraph==1.0.0 leidenalg==0.12.0; fi
        .venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(\"cuda:\", torch.cuda.get_device_name(0))'
        mkdir -p outputs/logs
        (setsid nohup bash -c 'PYTHONPATH=src .venv/bin/python -W ignore -m capstone tune mlp seq gnn && PYTHONPATH=src .venv/bin/python -W ignore -m capstone final mlp seq gnn' > outputs/logs/q1.log 2>&1 < /dev/null &)
        (setsid nohup bash -c 'PYTHONPATH=src .venv/bin/python -W ignore -m capstone tune cartelnet && PYTHONPATH=src .venv/bin/python -W ignore -m capstone final cartelnet cartelnet_noident tabseq' > outputs/logs/q2.log 2>&1 < /dev/null &)
        sleep 5; pgrep -fa 'capstone' | head"
  ;;
status)
  $SSH "cd ~/cap; for q in q1 q2; do echo == \$q; grep -v -i warn outputs/logs/\$q.log | tail -n ${2:-8}; done; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; pgrep -fa 'capstone (tune|final)' | wc -l"
  ;;
pull)
  $SSH "cd ~/cap && tar -czf ~/cap_out.tgz outputs"
  $G compute scp "$VM":~/cap_out.tgz /tmp/ --zone "$ZONE"
  rm -rf /tmp/cap_pull && mkdir -p /tmp/cap_pull && tar -C /tmp/cap_pull -xzf /tmp/cap_out.tgz
  for d in scores tables models logs tuning final; do mkdir -p "$HERE/outputs/$d"; [ -d /tmp/cap_pull/outputs/$d ] && cp -R /tmp/cap_pull/outputs/$d/. "$HERE/outputs/$d/"; done
  [ -f /tmp/cap_pull/outputs/logs/manifest.jsonl ] && cp /tmp/cap_pull/outputs/logs/manifest.jsonl "$HERE/outputs/logs/manifest_cloud.jsonl"
  echo "pulled into $HERE/outputs"
  ;;
down)
  $G compute instances delete "$VM" --zone "$ZONE" --quiet
  $G compute instances list --filter="labels.purpose=dl-capstone" --format="value(name)"
  ;;
*) sed -n 2,10p "$0" ;;
esac

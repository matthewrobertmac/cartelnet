#!/bin/bash
# Try zones in order; first success wins. Writes zone to logs/vm_zone.txt
P=zorro-493007; NAME=e8-overcharge
COMMON="--project $P --max-run-duration=4h --instance-termination-action=DELETE --provisioning-model=STANDARD --labels purpose=dl-capstone,experiment=e8,created-by=claude,owner=mmacfarlane --image-family pytorch-2-9-cu129-ubuntu-2404-nvidia-580 --image-project deeplearning-platform-release --maintenance-policy TERMINATE --boot-disk-size 100GB --metadata install-nvidia-driver=True --scopes cloud-platform"
OUT=/Users/taras/DeepLearning/cartel-capstone/experiments/e8_overcharge/logs
for spec in "asia-northeast1-a g2-standard-8 nvidia-l4" "asia-east1-a g2-standard-8 nvidia-l4" "asia-southeast1-b g2-standard-8 nvidia-l4" "us-central1-b n1-standard-8 nvidia-tesla-t4" "us-central1-c n1-standard-8 nvidia-tesla-t4" "asia-east1-a n1-standard-8 nvidia-tesla-t4" "asia-northeast1-a a2-highgpu-1g nvidia-tesla-a100"; do
  set -- $spec
  echo "$(date) trying $1 $2 $3"
  if gcloud compute instances create $NAME --zone $1 --machine-type $2 --accelerator type=$3,count=1 $COMMON 2>&1; then
    echo "$1 $2 $3" > $OUT/vm_zone.txt; echo "$(date) CREATED $1"; exit 0
  fi
done
echo FAILED_ALL; exit 1

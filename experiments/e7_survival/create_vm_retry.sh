#!/bin/bash
# Retry the E7 zone list, then the shared fallback from EXPERIMENTS.md (T4 in other experiments' zones, then A100).
P=zorro-493007; NAME=e7-survival
COMMON="--project $P --max-run-duration=4h --instance-termination-action=DELETE \
 --labels purpose=dl-capstone,experiment=e7,created-by=claude,owner=mmacfarlane \
 --image-family pytorch-2-9-cu129-ubuntu-2404-nvidia-580 --image-project deeplearning-platform-release \
 --maintenance-policy TERMINATE --boot-disk-size 100GB --metadata install-nvidia-driver=True --scopes cloud-platform"
try() { echo "== $(date +%T) $1 $2 $3"; gcloud compute instances create $NAME --zone $1 --machine-type $2 --accelerator type=$3,count=1 $COMMON 2>&1 | grep -E "RUNNING|STOCKOUT|exist|ERROR" | head -2; \
  gcloud compute instances list --project $P --filter="labels.experiment=e7" --format="value(name,zone,status)" | grep -q . && { echo "OK $1 $2"; exit 0; }; }
for round in 1 2; do
 for z in europe-west1-b europe-west1-c europe-west2-a europe-west2-b; do try $z g2-standard-8 nvidia-l4; done
 for z in europe-west1-b europe-west2-a; do try $z n1-standard-8 nvidia-tesla-t4; done
done
for z in europe-west1-c europe-west1-d europe-west4-a europe-west4-b europe-west4-c us-east1-c us-east1-d us-west1-b us-central1-b us-central1-a; do try $z n1-standard-8 nvidia-tesla-t4; done
for z in europe-west4-a europe-west4-b us-central1-a us-central1-b us-central1-c; do try $z a2-highgpu-1g nvidia-tesla-a100; done
echo FAILED; exit 1

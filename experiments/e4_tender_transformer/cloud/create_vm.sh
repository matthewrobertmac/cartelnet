#!/bin/bash
# Try zones in order; first success wins. Writes chosen zone to logs/vm_zone.txt
P=zorro-493007; NAME=e4-tender-transformer
D=$(cd "$(dirname "$0")/.." && pwd)
COMMON="--project $P --image-family pytorch-2-9-cu129-ubuntu-2404-nvidia-580 --image-project deeplearning-platform-release --maintenance-policy TERMINATE --boot-disk-size 100GB --metadata install-nvidia-driver=True --max-run-duration=4h --instance-termination-action=DELETE --labels purpose=dl-capstone,experiment=e4,created-by=claude,owner=mmacfarlane --scopes cloud-platform"
try() { # zone machine acc
  echo "== trying $1 $2 $3"
  if gcloud compute instances create $NAME --zone $1 --machine-type $2 --accelerator type=$3,count=1 $COMMON 2>&1; then echo "$1 $2 $3" > $D/logs/vm_zone.txt; exit 0; fi
}
for z in us-west1-a us-west1-b us-west4-a; do try $z g2-standard-8 nvidia-l4; done
for z in us-west1-b us-west1-a; do try $z n1-standard-8 nvidia-tesla-t4; done
for z in us-west1-b us-central1-a; do try $z a2-highgpu-1g nvidia-tesla-a100; done
echo ALL_FAILED; exit 1

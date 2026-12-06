#!/bin/bash
# Try zones in order; first success wins.
P=zorro-493007; NAME=e7-survival
COMMON="--project $P --max-run-duration=4h --instance-termination-action=DELETE --provisioning-model=STANDARD \
 --labels purpose=dl-capstone,experiment=e7,created-by=claude,owner=mmacfarlane \
 --image-family pytorch-2-9-cu129-ubuntu-2404-nvidia-580 --image-project deeplearning-platform-release \
 --maintenance-policy TERMINATE --boot-disk-size 100GB --metadata install-nvidia-driver=True --scopes cloud-platform"
try() { echo "== $1 $2 $3"; gcloud compute instances create $NAME --zone $1 --machine-type $2 --accelerator type=$3,count=1 $COMMON && { echo "OK $1 $2"; exit 0; }; }
for z in europe-west1-b europe-west1-c europe-west2-a europe-west2-b; do try $z g2-standard-8 nvidia-l4; done
for z in europe-west1-b europe-west2-a; do try $z n1-standard-8 nvidia-tesla-t4; done
try europe-west1-b a2-highgpu-1g nvidia-tesla-a100
exit 1

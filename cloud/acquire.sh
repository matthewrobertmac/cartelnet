#!/usr/bin/env bash
# Try to bring up to TARGET single-GPU VMs (each auto-deletes after 2 h). Appends "name zone gpus type" to cloud/vms.txt.
cd "$(dirname "$0")/.."
TARGET=${TARGET:-2}
mk() { gcloud --project zorro-493007 compute instances create "$1" --zone "$2" --machine-type "$3" \
    --accelerator type=$4,count=1 --maintenance-policy TERMINATE \
    --image-family pytorch-2-9-cu129-ubuntu-2404-nvidia-580 --image-project deeplearning-platform-release \
    --boot-disk-size 100GB --boot-disk-type pd-ssd --boot-disk-auto-delete --metadata install-nvidia-driver=True \
    --max-run-duration=2h --instance-termination-action=DELETE \
    --labels purpose=dl-capstone,created-by=claude,owner=mmacfarlane > /tmp/mk_$1.log 2>&1; }
specs=(
 "us-east1-d g2-standard-16 nvidia-l4"
 "us-central1-a g2-standard-16 nvidia-l4" "us-central1-b g2-standard-16 nvidia-l4" "us-central1-c g2-standard-16 nvidia-l4"
 "us-east4-a g2-standard-16 nvidia-l4" "us-east4-c g2-standard-16 nvidia-l4" "us-west1-a g2-standard-16 nvidia-l4"
 "us-west1-b g2-standard-16 nvidia-l4" "us-west4-a g2-standard-16 nvidia-l4" "europe-west4-b g2-standard-16 nvidia-l4"
 "europe-west4-c g2-standard-16 nvidia-l4" "europe-west1-b g2-standard-16 nvidia-l4" "europe-west2-a g2-standard-16 nvidia-l4"
 "europe-west3-a g2-standard-16 nvidia-l4" "asia-east1-a g2-standard-16 nvidia-l4" "asia-northeast1-a g2-standard-16 nvidia-l4"
 "us-central1-a a2-highgpu-1g nvidia-tesla-a100" "us-central1-b a2-highgpu-1g nvidia-tesla-a100" "us-central1-c a2-highgpu-1g nvidia-tesla-a100"
 "us-east1-b a2-highgpu-1g nvidia-tesla-a100" "europe-west4-a a2-highgpu-1g nvidia-tesla-a100" "europe-west4-b a2-highgpu-1g nvidia-tesla-a100"
 "us-central1-a n1-standard-16 nvidia-tesla-t4" "us-central1-b n1-standard-16 nvidia-tesla-t4" "us-east1-c n1-standard-16 nvidia-tesla-t4"
 "us-east1-d n1-standard-16 nvidia-tesla-t4" "us-west1-b n1-standard-16 nvidia-tesla-t4" "europe-west4-b n1-standard-16 nvidia-tesla-t4"
 "europe-west4-c n1-standard-16 nvidia-tesla-t4" "us-east4-c n1-standard-16 nvidia-tesla-t4")
i=0
for s in "${specs[@]}"; do
  have=$(wc -l < cloud/vms.txt)
  [ "$have" -ge "$TARGET" ] && break
  set -- $s; i=$((i+1)); name="dlcap-$i"
  if mk $name $1 $2 $3; then echo "$name $1 1 $3" >> cloud/vms.txt; echo "OK $name $s";
  else echo "FAIL $s: $(grep -o "does not have enough\|Quota .[A-Z_0-9]*. exceeded\|Invalid[^.]*\|not supported[^.]*" /tmp/mk_$name.log | head -1)"; fi
done
echo "VMs:"; cat cloud/vms.txt

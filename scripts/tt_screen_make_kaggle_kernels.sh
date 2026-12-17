#!/bin/bash
# make_kernels.sh PARTITION PLAN TAKES NAME_PREFIX
set -e
cd ~/tt-screen/kernels
for k in 0 1 2; do
  d=$4-fold$k; rm -rf $d; mkdir -p $d
  sed -e "s/__FOLD__/$k/" -e "s/__PARTITION__/$1/" -e "s/__PLAN__/$2/" -e "s/__TAKES__/$3/" ~/tt-screen/tt_screen_kernel.py > $d/kernel.py
  cat > $d/kernel-metadata.json <<META
{"id": "justletmehaveaname/$d", "title": "$d", "code_file": "kernel.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": false, "enable_tpu": false, "enable_internet": false,
 "dataset_sources": ["justletmehaveaname/raabta-tt-screen-bundle", "hudanahmad/raabtaai-psl-poses-by-sentence"],
 "kernel_sources": [], "competition_sources": [], "model_sources": []}
META
  kaggle kernels push -p $d 2>&1 | tail -1
done

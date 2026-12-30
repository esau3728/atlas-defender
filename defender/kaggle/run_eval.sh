#!/bin/sh
cd "$(dirname "$0")"
K=../../.venv/bin/kaggle
$K datasets create -p adapters_ds --dir-mode zip 2>&1 | grep -v -i warn | tail -2
for i in $(seq 1 40); do s=$($K datasets status esaungoma/atlas-defender-adapters 2>&1 | tail -1); echo "dataset: $s"; case "$s" in *ready*) break;; esac; sleep 10; done
$K kernels push -p kernel_eval 2>&1 | grep -v -i warn | tail -1
echo "eval kernel pushed"

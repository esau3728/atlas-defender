#!/bin/sh
cd "$(dirname "$0")" && ../../.venv/bin/kaggle kernels status esaungoma/atlas-defender-train-v2 2>&1 | tail -1

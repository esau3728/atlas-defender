#!/bin/sh
cd "$(dirname "$0")" && ../../.venv/bin/kaggle kernels status esaungoma/atlas-defender-eval-v7 2>&1 | tail -1

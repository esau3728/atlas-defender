#!/bin/sh
cd "$(dirname "$0")" && ../../.venv/bin/kaggle kernels status esaungoma/atlas-defender-v7-smoke 2>&1 | tail -1

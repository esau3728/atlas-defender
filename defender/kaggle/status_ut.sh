#!/bin/sh
cd "$(dirname "$0")" && ../../.venv/bin/kaggle kernels status esaungoma/atlas-defender-user-tests 2>&1 | grep -v -i warn

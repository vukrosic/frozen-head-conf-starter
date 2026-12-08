#!/bin/sh
# Main protocol: grid.jsonl (9 runs, each 10 s or less on a laptop CPU). Each run's result is checked against grid.jsonl.
set -e
cd "$(dirname "$0")"
[ -f testbed/data/fineweb_val_000000.slice ] || python3 -I testbed/prepare_data.py
python3 analysis/rerun_grid.py grid.jsonl

#!/bin/sh
# Main protocol: grid.jsonl, 12 runs of 2-19 s each on one server CPU thread. They show QK-norm raising the loss at 50 steps (widths 32, 64, 96) and lowering it at 334-400 steps (widths 48, 64).
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl

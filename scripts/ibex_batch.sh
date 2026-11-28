#!/bin/bash
# Log N random-knob Ibex runs on sky130hd, then write the go/no-go analysis.
# A stage that runs longer than 90 minutes is stopped and counts as failed.
# If a collector is still busy with the reference (default) run, wait for that
# run to be logged, stop that collector, and continue from here.
#   bash scripts/ibex_batch.sh 4
N="${1:-4}"
cd "$(dirname "$0")/.."
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"
LOG=logs/ibex_sky130hd.jsonl
if pgrep -f flowtune.collect >/dev/null; then
  while [ "$(wc -l < "$LOG" 2>/dev/null || echo 0)" -lt 2 ]; do sleep 20; done
  pkill -f flowtune.collect
  docker ps -q --filter ancestor=openroad/orfs:latest | xargs docker kill >/dev/null 2>&1
  sleep 5
fi
caffeinate -i python3 -u -m flowtune.collect --backend orfs --platform sky130hd --design ibex \
  --clock-period 8.0 --work-dir orfs_work --reference results/ref_ibex_sky130hd.json \
  --policy random --n "$N" --timeout-minutes 90 --out "$LOG" >> logs/ibex_collect.log 2>&1
python3 -m flowtune.analyze "$LOG" > results/ibex_analysis.txt 2>&1

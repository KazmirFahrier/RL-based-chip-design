#!/bin/bash
# Step 2 on the cluster, after the smoke test passed: one reference run of
# Ibex (skipped if results/ref_ibex_sky130hd_ice.json exists), then the array
# of random-knob runs (8 tasks x 12 runs by default). A stage that runs longer
# than 30 minutes is stopped and logged as a failed run.
#   cd ~/rl-chip && bash scripts/ice_step2.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p logs results
if [ -s results/ref_ibex_sky130hd_ice.json ]; then
  ARR=$(sbatch --parsable scripts/ice_collect.sbatch)
  echo "reference already present; submitted array=$ARR"
else
  REF=$(sbatch --parsable scripts/ice_reference.sbatch)
  ARR=$(sbatch --parsable --dependency=afterok:$REF scripts/ice_collect.sbatch)
  echo "submitted: reference=$REF array=$ARR"
fi
echo "watch with:   squeue -u \$USER"
echo "afterwards:   python3 -m flowtune.analyze logs/ibex_ice_*.jsonl"

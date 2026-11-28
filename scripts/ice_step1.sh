#!/bin/bash
# Step 1 on the cluster: fetch the image, then run the gcd smoke test.
#   cd ~/rl-chip && bash scripts/ice_step1.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p logs results
PULL=$(sbatch --parsable scripts/ice_pull.sbatch)
PROBE=$(sbatch --parsable --dependency=afterok:$PULL scripts/ice_probe.sbatch)
echo "submitted: pull=$PULL probe=$PROBE"
echo "watch with:   squeue -u \$USER"
echo "then read:    clear; tail -5 logs/slurm-orfs-pull-$PULL.out; cat logs/slurm-orfs-probe-$PROBE.out"

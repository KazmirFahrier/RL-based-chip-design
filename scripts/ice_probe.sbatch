#!/bin/bash
# Smoke test: one default run of the tiny gcd design through the backend.
#SBATCH --job-name=orfs-probe
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm-%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
export ORFS_SIF="${ORFS_SIF:-$HOME/scratch/orfs.sif}"
python3 -u -m flowtune.backends.orfs --platform sky130hd --design gcd --clock-period 1.1 \
  --work-dir "$HOME/scratch/orfs_work_probe" \
  --make-cmd "bash scripts/orfs_make_apptainer.sh" | head -12

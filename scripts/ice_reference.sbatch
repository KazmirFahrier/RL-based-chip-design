#!/bin/bash
# Slurm job: one default-flow Ibex run, saved as the reference for the array job.
#
#   sbatch scripts/ice_reference.sbatch                       # once: default flow = reference
#   sbatch --dependency=afterok:<jobid> scripts/ice_collect.sbatch
#   python3 -m flowtune.analyze logs/ibex_ice_*.jsonl         # afterwards
#
# Settings match what scripts/ice_check.sh reported on 2026-11-27: account coc,
# partition ice-cpu (18 h limit, 24+ cores per node), Apptainer 1.5.5 on compute nodes.
#SBATCH --job-name=ibex-reference
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
command -v apptainer >/dev/null || module load apptainer
export ORFS_SIF="${ORFS_SIF:-$HOME/scratch/orfs.sif}"
ID="${SLURM_ARRAY_TASK_ID:-0}"
python3 -u -m flowtune.collect --backend orfs --platform sky130hd --design ibex \
  --clock-period 8.0 --threads "$SLURM_CPUS_PER_TASK" \
  --work-dir "$HOME/scratch/orfs_work_ref" \
  --make-cmd "bash scripts/orfs_make_apptainer.sh" \
  --reference results/ref_ibex_sky130hd_ice.json \
  --policy random --seed 0 --n 0 --timeout-minutes 30 \
  --out "logs/ibex_ice_ref.jsonl"

#!/bin/bash
# Slurm array job: every task logs N random-knob Ibex runs into its own file.
#
#   sbatch scripts/ice_reference.sbatch                       # once: default flow = reference
#   sbatch --dependency=afterok:<jobid> scripts/ice_collect.sbatch
#   python3 -m flowtune.analyze logs/ibex_ice_*.jsonl         # afterwards
#
# Settings match what scripts/ice_check.sh reported on 2026-11-27: account coc,
# partition ice-cpu (18 h limit, 24+ cores per node), Apptainer 1.5.5 on compute nodes.
#SBATCH --job-name=ibex-collect
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-7%4
#SBATCH --output=logs/slurm-%x-%A_%a.out
set -e
cd "$SLURM_SUBMIT_DIR"
command -v apptainer >/dev/null || module load apptainer
export ORFS_SIF="${ORFS_SIF:-$HOME/scratch/orfs.sif}"
ID="${SLURM_ARRAY_TASK_ID:-0}"
python3 -u -m flowtune.collect --backend orfs --platform sky130hd --design ibex \
  --clock-period 8.0 --threads "$SLURM_CPUS_PER_TASK" \
  --work-dir "$HOME/scratch/orfs_work_$ID" \
  --make-cmd "bash scripts/orfs_make_apptainer.sh" \
  --reference results/ref_ibex_sky130hd_ice.json \
  --policy random --seed $((1000 * (ID + 1))) --n "${N_RUNS:-12}" --timeout-minutes 30 \
  --out "logs/ibex_ice_$ID.jsonl"

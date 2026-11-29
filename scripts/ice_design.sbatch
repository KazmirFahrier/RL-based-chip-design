#!/bin/bash
# One design on the cluster. Submitted by scripts/ice_step3.sh, which sets
# TAG, DESIGN, CLOCK, UTIL_BASE and SET_CLOCK through --export.
#   plain job  -> the default flow once, saved as the design's reference
#   array job  -> N_RUNS random-knob runs per task, into logs/ice_<TAG>_<task>.jsonl
# Each stage is limited to twice the default flow's total time (at least 10
# minutes); a run that hits the limit is logged as failed.
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=17:00:00
#SBATCH --output=logs/slurm-%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
: "${TAG:?}" "${DESIGN:?}" "${CLOCK:?}" "${UTIL_BASE:?}"
export ORFS_SIF="${ORFS_SIF:-$HOME/scratch/orfs.sif}"
EXTRA=""
[ "${SET_CLOCK:-0}" = 1 ] && EXTRA="--set-clock"
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
  ID="$SLURM_ARRAY_TASK_ID"; N="${N_RUNS:-12}"; SEED=$((1000 * (ID + 1)))
else
  ID=ref; N=0; SEED=0
fi
python3 -u -m flowtune.collect --backend orfs --platform sky130hd --design "$DESIGN" \
  --clock-period "$CLOCK" --util-base "$UTIL_BASE" $EXTRA --threads "$SLURM_CPUS_PER_TASK" \
  --work-dir "$HOME/scratch/orfs_work_${TAG}_$ID" \
  --make-cmd "bash scripts/orfs_make_apptainer.sh" \
  --reference "results/ref_${TAG}_ice.json" \
  --policy random --seed "$SEED" --n "$N" --timeout-minutes 120 --timeout-factor 2 \
  --out "logs/ice_${TAG}_$ID.jsonl"

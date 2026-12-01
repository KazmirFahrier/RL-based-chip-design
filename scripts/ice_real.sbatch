#!/bin/bash
# One budgeted tuning session of one method on the real flow (see
# flowtune/realrun.py). Submitted as an array by scripts/ice_step4.sh, which
# sets MODEL, DESIGN and UTIL_BASE. Array index -> (method, seed):
#   index / NSEEDS picks the method, index % NSEEDS the seed.
# For ppo, seed k uses the k-th independently trained policy.
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%A_%a.out
set -e
cd "$SLURM_SUBMIT_DIR"
: "${MODEL:?}" "${DESIGN:?}" "${UTIL_BASE:?}"
export ORFS_SIF="${ORFS_SIF:-$HOME/scratch/orfs.sif}"
METHODS=(successive_halving tpe threshold_abort prior_abort_local ppo)
NSEEDS="${NSEEDS:-3}"
IDX="$SLURM_ARRAY_TASK_ID"
METHOD="${METHODS[$((IDX / NSEEDS))]}"
SEED=$((IDX % NSEEDS))
python3 -u -m flowtune.realrun --model "models/$MODEL.json" --design "$DESIGN" --util-base "$UTIL_BASE" \
  --method "$METHOD" --lodo results/lodo/lodo.json --policy "results/lodo/ppo_heldout_${MODEL}_${SEED}.npz" \
  --budget-factor "${BUDGET_FACTOR:-8}" --seed "$SEED" --threads "$SLURM_CPUS_PER_TASK" \
  --work-dir "$HOME/scratch/real_${MODEL}_${METHOD}_$SEED" \
  --make-cmd "bash scripts/orfs_make_apptainer.sh" \
  --out "logs/real_${MODEL}_${METHOD}_$SEED.jsonl"

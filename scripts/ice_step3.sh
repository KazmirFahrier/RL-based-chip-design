#!/bin/bash
# Step 3 on the cluster: the cross-design experiment. For each design, one
# reference run, then 8 tasks x 12 random-knob runs (2 tasks at a time).
#
#   cd ~/rl-chip && bash scripts/ice_step3.sh                 # all four
#   cd ~/rl-chip && bash scripts/ice_step3.sh aes jpeg        # a subset
#
# tag        design     clock (ns)  default utilization  force clock
#   riscv32i riscv32i   6.0         45                   no
#   aes      aes        3.6         35                   no
#   jpeg     jpeg       5           50                   no
#   ibex7    ibex       7.0         50                   yes (design default is 8.0)
set -e
cd "$(dirname "$0")/.."
mkdir -p logs results
submit() {
  local V="ALL,TAG=$1,DESIGN=$2,CLOCK=$3,UTIL_BASE=$4,SET_CLOCK=$5"
  local REF ARR
  REF=$(sbatch --parsable --job-name="ref-$1" --time=04:00:00 --export="$V" scripts/ice_design.sbatch)
  ARR=$(sbatch --parsable --job-name="col-$1" --array=0-7%2 --output="logs/slurm-%x-%A_%a.out" \
        --dependency=afterok:"$REF" --export="$V" scripts/ice_design.sbatch)
  echo "$1: reference=$REF array=$ARR"
}
WANT="${*:-riscv32i aes jpeg ibex7}"
for t in $WANT; do
  case "$t" in
    riscv32i) submit riscv32i riscv32i 6.0 45 0 ;;
    aes)      submit aes      aes      3.6 35 0 ;;
    jpeg)     submit jpeg     jpeg     5   50 0 ;;
    ibex7)    submit ibex7    ibex     7.0 50 1 ;;
    *) echo "unknown design tag: $t" ;;
  esac
done
echo "watch with:   squeue -u \$USER"
echo "afterwards:   python3 -m flowtune.compare ibex='logs/ibex_ice_*.jsonl' riscv32i='logs/ice_riscv32i_*.jsonl' aes='logs/ice_aes_*.jsonl' jpeg='logs/ice_jpeg_*.jsonl' ibex7='logs/ice_ibex7_*.jsonl'"

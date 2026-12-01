#!/bin/bash
# Step 4 on the cluster: the real-flow comparison. For each design, 5 methods
# x 3 seeds = 15 sessions, each with a budget of 8x the design's default run
# time, 5 sessions at a time. Every method's settings were learned on the
# OTHER designs (results/lodo/lodo.json).
#
#   cd ~/rl-chip && bash scripts/ice_step4.sh riscv32i        # pilot: about 40 min per session
#   cd ~/rl-chip && bash scripts/ice_step4.sh ibex aes jpeg   # about 2.5-3 h per session
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
[ -s results/lodo/lodo.json ] || { echo "results/lodo/lodo.json missing"; exit 1; }
submit() {
  local J
  J=$(sbatch --parsable --job-name="real-$1" --array=0-14%5 \
      --export="ALL,MODEL=$1,DESIGN=$2,UTIL_BASE=$3" scripts/ice_real.sbatch)
  echo "$1: array=$J"
}
for t in "$@"; do
  case "$t" in
    riscv32i) submit riscv32i riscv32i 45 ;;
    aes)      submit aes      aes      35 ;;
    jpeg)     submit jpeg     jpeg     50 ;;
    ibex)     submit ibex     ibex     50 ;;
    *) echo "unknown design tag: $t" ;;
  esac
done
echo "watch with:   squeue -u \$USER"
echo "afterwards:   python3 -m flowtune.realsummary 'logs/real_*.jsonl'"

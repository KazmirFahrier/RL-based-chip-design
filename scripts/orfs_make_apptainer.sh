#!/bin/bash
# Same job as orfs_make.sh, for clusters that have Apptainer instead of Docker
# (for example Georgia Tech PACE). Runs `make <args>` for OpenROAD-flow-scripts
# inside the image file $ORFS_SIF; every output goes to $ORFS_WORK.
#
#   apptainer pull $ORFS_SIF docker://openroad/orfs:latest      # once
#   bash scripts/orfs_make_apptainer.sh DESIGN_CONFIG=designs/sky130hd/gcd/config.mk finish
#
# NOT YET RUN on a cluster. --writable-tmpfs is there because the image is
# read-only under Apptainer and ORFS may write small files outside WORK_HOME.
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${ORFS_WORK:-$HERE/orfs_work}"
SIF="${ORFS_SIF:-$HOME/scratch/orfs.sif}"
mkdir -p "$WORK"
exec apptainer exec --cleanenv --writable-tmpfs --bind "$WORK":/work \
  --env "ORFS_CLK_PERIOD=${ORFS_CLK_PERIOD:-}" --env "ORFS_SDC_SRC=${ORFS_SDC_SRC:-}" \
  --pwd /OpenROAD-flow-scripts/flow "$SIF" \
  bash -c 'source ../env.sh >/dev/null 2>&1
    if [ -n "$ORFS_CLK_PERIOD" ]; then   # force the clock period through a copy of the SDC
      sed "s/^set clk_period .*/set clk_period $ORFS_CLK_PERIOD/" "$ORFS_SDC_SRC" > /work/clk_override.sdc
      set -- "SDC_FILE=/work/clk_override.sdc" "$@"
    fi
    make WORK_HOME=/work "$@"' _ "$@"

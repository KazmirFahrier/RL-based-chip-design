#!/bin/bash
# Run `make <args>` for OpenROAD-flow-scripts inside the openroad/orfs Docker
# image. Designs and platforms come from the image; every output (logs,
# results, reports, objects) goes to $ORFS_WORK on the host, mounted at /work.
#
#   scripts/orfs_make.sh DESIGN_CONFIG=designs/sky130hd/gcd/config.mk FLOW_VARIANT=base finish
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${ORFS_WORK:-$HERE/orfs_work}"
IMAGE="${ORFS_IMAGE:-openroad/orfs:latest}"
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"
mkdir -p "$WORK"
exec docker run --rm --name "${ORFS_CONTAINER:-orfs_$$}" --platform linux/amd64 -v "$WORK":/work \
  -e ORFS_CLK_PERIOD -e ORFS_SDC_SRC \
  -w /OpenROAD-flow-scripts/flow "$IMAGE" \
  bash -c 'source ../env.sh >/dev/null 2>&1
    if [ -n "$ORFS_CLK_PERIOD" ]; then   # force the clock period through a copy of the SDC
      sed "s/^set clk_period .*/set clk_period $ORFS_CLK_PERIOD/" "$ORFS_SDC_SRC" > /work/clk_override.sdc
      set -- "SDC_FILE=/work/clk_override.sdc" "$@"
    fi
    make WORK_HOME=/work "$@"' _ "$@"

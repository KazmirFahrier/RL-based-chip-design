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
  -w /OpenROAD-flow-scripts/flow "$IMAGE" \
  bash -c 'source ../env.sh >/dev/null 2>&1; make WORK_HOME=/work "$@"' _ "$@"

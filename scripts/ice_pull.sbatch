#!/bin/bash
# Download the OpenROAD-flow-scripts image and convert it for Apptainer.
# Apptainer exists only on compute nodes, so this has to be a job.
#SBATCH --job-name=orfs-pull
#SBATCH --account=coc
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm-%x-%j.out
set -e
export ORFS_SIF="${ORFS_SIF:-$HOME/scratch/orfs.sif}"
export APPTAINER_CACHEDIR="$HOME/scratch/.apptainer_cache"
mkdir -p "$APPTAINER_CACHEDIR"
if [ -s "$ORFS_SIF" ]; then echo "image already present: $ORFS_SIF"; exit 0; fi
apptainer pull "$ORFS_SIF" docker://openroad/orfs:latest
ls -lh "$ORFS_SIF"

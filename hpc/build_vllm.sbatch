#!/bin/bash
# Build the vLLM Apptainer image from the official Docker image (run once).
#
#   sbatch hpc/build_vllm.sbatch
#
# Writes one file, $PROJECT/$USER/containers/vllm-<version>.sif, and changes nothing
# else. Runs on a CPU node because building is too heavy for a login node; the node
# needs internet access (--constraint=inet) to download the image from Docker Hub.
# The vLLM version is pinned so every benchmark output can name the exact server.
#SBATCH --job-name=build-vllm
#SBATCH --partition=scc-cpu
#SBATCH --constraint=inet
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=build-vllm-%j.log

set -euo pipefail

VLLM_VERSION=v0.35.0
OUT_DIR="$PROJECT/$USER/containers"
SIF="$OUT_DIR/vllm-$VLLM_VERSION.sif"

module load apptainer
mkdir -p "$OUT_DIR"

if [[ -e "$SIF" ]]; then
    echo "$SIF already exists; nothing to do."
    exit 0
fi

# Download layers into job-local scratch, not into the 60 GB home folder.
export APPTAINER_CACHEDIR="${TMPDIR:-/tmp}/apptainer-cache-$SLURM_JOB_ID"
export APPTAINER_TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "$APPTAINER_CACHEDIR"

echo "Pulling vllm/vllm-openai:$VLLM_VERSION -> $SIF"
apptainer pull "$SIF" "docker://vllm/vllm-openai:$VLLM_VERSION"

ls -lh "$SIF"
echo "Done. Next: sbatch hpc/check_vllm.sbatch"

#!/bin/bash
# Check that the vLLM image sees a GPU (run once after build_vllm.sbatch).
#
#   sbatch hpc/check_vllm.sbatch
#
# Prints the GPU, the driver version and what PyTorch/vLLM inside the image report.
# "CUDA available: True" means the image and the node's driver work together.
#SBATCH --job-name=check-vllm
#SBATCH --partition=scc-gpu
#SBATCH -G A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=check-vllm-%j.log

set -euo pipefail

VLLM_VERSION=v0.35.0
SIF="$PROJECT/$USER/containers/vllm-$VLLM_VERSION.sif"

module load apptainer

echo "== GPU and driver on the node"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== Inside the image"
apptainer exec --nv "$SIF" python3 -c "
import torch, vllm
print('vLLM', vllm.__version__, '| torch', torch.__version__, '| CUDA', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
"

#!/bin/bash
# Install the few Python packages our benchmark runner needs, for the vLLM image's Python.
# Run once on a login node (it needs internet), from the repository root:
#
#   bash hpc/setup_env.sh
#
# Only packages the image does not already have are installed, into
# $HOME/.aiscience-pydeps. That folder is put on PYTHONPATH for the runner only, never
# for the vLLM server, so the server keeps the image's own package versions.
set -euo pipefail

VLLM_VERSION=v0.35.0
SIF="$PROJECT/$USER/containers/vllm-$VLLM_VERSION.sif"
DEPS="$HOME/.aiscience-pydeps"

module load apptainer

missing=$(apptainer exec "$SIF" python3 -c "
import importlib.util as u
need = {'pandas': 'pandas', 'pyarrow': 'pyarrow', 'yaml': 'pyyaml',
        'requests': 'requests', 'dotenv': 'python-dotenv'}
print(' '.join(pkg for mod, pkg in need.items() if u.find_spec(mod) is None))
")

if [[ -z "$missing" ]]; then
    echo "The image already has every package the runner needs."
    exit 0
fi

echo "Installing into $DEPS: $missing"
mkdir -p "$DEPS"
# pip if the image has it, otherwise uv (which the vLLM images are built with).
apptainer exec "$SIF" bash -c "
    python3 -m pip install --quiet --target '$DEPS' $missing 2>/dev/null ||
    uv pip install --quiet --python python3 --target '$DEPS' $missing
"
echo "Done."

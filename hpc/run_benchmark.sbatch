#!/bin/bash
# Serve one model with vLLM and run the AI-intervention benchmark against it.
# Submit from the repository root; arguments after the model go to run_intervention.py:
#
#   sbatch hpc/run_benchmark.sbatch Qwen/Qwen3.8-27B --per-domain 2   # small test
#   sbatch hpc/run_benchmark.sbatch Qwen/Qwen3.8-27B                  # all abstracts
#   sbatch -G A100:4 --mem=128G hpc/run_benchmark.sbatch meta-llama/Llama-3.3-70B-Instruct
#
# The model is read from $HF_HOME (offline: nothing is downloaded). Outputs are appended to
# data/interim/intervention/benchmark-<model>.jsonl, one file per model so that jobs can
# run at the same time; a re-run only fills in what is missing, so a job that hits its
# time limit can simply be submitted again.
#SBATCH --job-name=benchmark
#SBATCH --partition=scc-gpu
#SBATCH --nodes=1
#SBATCH -G A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=benchmark-%j.log

set -euo pipefail

MODEL=${1:?usage: sbatch hpc/run_benchmark.sbatch <hf-model-id> [runner options]}
shift
VLLM_VERSION=v0.35.0
SIF="$PROJECT/$USER/containers/vllm-$VLLM_VERSION.sif"
REPO="$SLURM_SUBMIT_DIR"
DEPS="$HOME/.aiscience-pydeps"
NGPU=$(nvidia-smi -L | wc -l)
PORT=$((20000 + SLURM_JOB_ID % 10000))   # GPU nodes are shared: avoid fixed ports

# The project folder is a symlink; the container only sees paths that are bound into it.
export HF_HOME=$(realpath "${HF_HOME:-$PROJECT/hf}")
export HF_HUB_OFFLINE=1
SNAPSHOT=$(cat "$HF_HOME/hub/models--${MODEL//\//--}/refs/main")
export VLLM_MODEL_VERSION="$MODEL@$SNAPSHOT (vLLM $VLLM_VERSION)"

module load apptainer
mkdir -p "$REPO/logs"
SERVER_LOG="$REPO/logs/vllm-$SLURM_JOB_ID.log"
echo "Model $VLLM_MODEL_VERSION on $NGPU GPU(s), port $PORT; server log: $SERVER_LOG"

apptainer exec --nv --bind "$HF_HOME" "$SIF" \
    vllm serve "$MODEL" --served-model-name "$MODEL" --port "$PORT" \
    --tensor-parallel-size "$NGPU" --max-model-len 16384 --gpu-memory-utilization 0.90 \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null' EXIT

# Loading a large model from network storage can take many minutes.
for _ in $(seq 180); do
    curl -sf "http://localhost:$PORT/health" >/dev/null && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "vLLM stopped; see $SERVER_LOG"; tail -30 "$SERVER_LOG"; exit 1; }
    sleep 10
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vLLM not ready after 30 min"; exit 1; }
echo "Server ready after $SECONDS s"

cd "$REPO"
apptainer exec --bind "$HF_HOME" "$SIF" env \
    PYTHONPATH="$DEPS:$REPO/src" VLLM_BASE_URL="http://localhost:$PORT/v1" \
    python3 scripts/run_intervention.py --corpus benchmark \
    --config configs/intervention_main.yaml --only vllm --model "$MODEL" \
    --out "data/interim/intervention/benchmark-${MODEL//\//--}.jsonl" "$@"

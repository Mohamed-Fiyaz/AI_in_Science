# Running the benchmark on a GPU cluster (Slurm + Apptainer)

The full AI-intervention benchmark (RQ2) runs open-weight models self-hosted with
[vLLM](https://github.com/vllm-project/vllm) on a Slurm cluster (written for the GWDG
SCC, partition `scc-gpu`). vLLM runs inside an Apptainer image built from the official
Docker image, so nothing is installed on the cluster itself.

Assumed environment variables (set them in `~/.bashrc` on the cluster):

- `PROJECT`: the group's project folder (set by the cluster).
- `HF_HOME`: where Hugging Face models are stored, e.g. `$PROJECT/hf`. vLLM loads the
  models from there; compute nodes have no general internet access.

The image goes to `$PROJECT/$USER/containers/`; benchmark outputs and logs stay in the
repository folder. Shared folders (such as `$HF_HOME`) are only read.

## Steps

| Step | Command | What it does |
|---|---|---|
| 1 | `sbatch hpc/build_vllm.sbatch` | Downloads the pinned vLLM image (CPU node with internet) and saves it as `$PROJECT/$USER/containers/vllm-<version>.sif`. Once. |
| 2 | `sbatch hpc/check_vllm.sbatch` | Starts the image on one GPU and prints GPU, driver and CUDA status. Once. |
| 3 | `bash hpc/setup_env.sh` | On a login node: installs the runner's few Python packages that the image lacks into `$HOME/.aiscience-pydeps`. Once. |
| 4 | copy `data/processed/benchmark_corpus.parquet` to the same path on the cluster | The held-out abstracts are not in git. |
| 5 | `sbatch hpc/run_benchmark.sbatch <model> [--per-domain 2]` | Serves the model with vLLM and runs `scripts/run_intervention.py` against it. |

Run every command from the repository root. Check a job with `squeue --me`; its output
is in `<job-name>-<job-id>.log`, the vLLM server's own log in `logs/vllm-<job-id>.log`.

### How `run_benchmark.sbatch` works

1. Reads the model offline from `$HF_HOME` (`HF_HUB_OFFLINE=1`) and records the exact
   weights snapshot and vLLM version; every output stores them as `model_version`.
2. Starts `vllm serve` on all GPUs of the job (tensor parallel), on a port derived from
   the job ID (GPU nodes are shared), and waits until it answers.
3. Runs the runner for that one model (`--only vllm --model <model>`); outputs are appended
   to `data/interim/intervention/benchmark-<model>.jsonl` (one file per model). A re-run
   fills in only what is missing.
4. Stops the server when the job ends.

Models larger than one GPU need more GPUs, e.g. `sbatch -G A100:2 hpc/run_benchmark.sbatch
meta-llama/Llama-3.3-70B-Instruct`. Each model needs an entry with `provider: vllm` in
`configs/intervention_main.yaml`.

### Full benchmark (one job per model)

```
sbatch                      hpc/run_benchmark.sbatch Qwen/Qwen3.8-27B
sbatch                      hpc/run_benchmark.sbatch openai/gpt-oss-120b
sbatch -G A100:2             hpc/run_benchmark.sbatch google/gemma-4-31B-it
sbatch -G A100:4 --mem=128G hpc/run_benchmark.sbatch meta-llama/Llama-3.3-70B-Instruct
```

GPU counts leave room for the KV cache at the 16k context the job sets (a request may
use up to 8,000 output tokens). Jobs may run at the same time: each model writes its own file.

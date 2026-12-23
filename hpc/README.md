# Running the benchmark on a GPU cluster (Slurm + Apptainer)

The full AI-intervention benchmark (RQ2) runs open-weight models self-hosted with
[vLLM](https://github.com/vllm-project/vllm) on a Slurm cluster (written for the GWDG
SCC, partition `scc-gpu`). vLLM runs inside an Apptainer image built from the official
Docker image, so nothing is installed on the cluster itself.

Assumed environment variables (set them in `~/.bashrc` on the cluster):

- `PROJECT`: the group's project folder (set by the cluster).
- `HF_HOME`: where Hugging Face models are stored, e.g. `$PROJECT/hf`. vLLM loads the
  models from there; compute nodes have no general internet access.

Outputs go to `$PROJECT/$USER/`. Shared folders (such as `$HF_HOME`) are only read.

## Steps

| Step | Command | What it does |
|---|---|---|
| 1 | `sbatch hpc/build_vllm.sbatch` | Downloads the pinned vLLM image (CPU node with internet) and saves it as `$PROJECT/$USER/containers/vllm-<version>.sif`. Once. |
| 2 | `sbatch hpc/check_vllm.sbatch` | Starts the image on one GPU and prints GPU, driver and CUDA status. Once. |

Check a job with `squeue --me`; its output is in `<job-name>-<job-id>.log` in the folder
the job was submitted from. Further steps (serving a model and running
`scripts/run_intervention.py` against it) follow.

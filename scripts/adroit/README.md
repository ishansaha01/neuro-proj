# Running neurosim on Princeton Adroit

Set up on 2 Dec 2026 (ROADMAP change log). Everything lives on scratch, since home is about 10 GB.

| What | Where |
|---|---|
| Code (a copy of this working tree) | `/scratch/network/$USER/neuro-proj` |
| Conda environment (Python 3.11, `pip install -e ".[recon,dev]"`, torch with CUDA) | `/scratch/network/$USER/conda_envs/neurosim` |
| pip and conda caches | `/scratch/network/$USER/caches/` |

## Connect

`~/.ssh/config` on the Mac has `Host adroit` (adroit.princeton.edu) and `Host adroit-vis`, with connection sharing: the first `ssh adroit` asks for the password and Duo, later ones reuse it for 8 hours (`ssh -O exit adroit` closes it). Off campus, connect to the Princeton VPN first.

## Copy the code there

From the repository root on the Mac (the working tree, uncommitted changes and `.git` included; the local environment and outputs left out):

```bash
rsync -az --delete --exclude '.venv/' --exclude 'outputs/' --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.claude/' --exclude '.DS_Store' --exclude 'slurm-*.out' ./ adroit:/scratch/network/$USER/neuro-proj/
```

`--delete` makes the copy match the Mac; do not keep work that exists only on Adroit inside that folder, except under `outputs/`.

## Run jobs

From the repository root on Adroit; the scripts source `env.sh` (environment path, caches, thread counts):

```bash
sbatch scripts/adroit/unit_tests.slurm   # 868 tests, about 2.5 min on 8 cores
sbatch scripts/adroit/gpu_check.slurm    # PyTorch on one GPU
squeue -u $USER                          # queue; output in slurm-<job>-<id>.out
```

GPUs (partition `gpu`, measured 2 Dec): one node with 4 x A100 40 GB, one with 8 MIG slices `3g.20gb` of A100s, one with 2 x A40; `--gres=gpu:1` takes whichever is free. CPU partition `all`: nodes of 32 or more cores and 375 GB or more. Jobs up to 7 days.

To run experiment 11b (the learned skull prior) on another subject, see [`docs/RUN-learned-prior-subjects.md`](../../docs/RUN-learned-prior-subjects.md).

## Copy results back

```bash
rsync -az adroit:/scratch/network/$USER/neuro-proj/outputs/<run>/ outputs/<run>/
```

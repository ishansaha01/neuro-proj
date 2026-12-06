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

## Copy results back

```bash
rsync -az adroit:/scratch/network/$USER/neuro-proj/outputs/<run>/ outputs/<run>/
```

## On Della instead of Adroit

Added 4 Dec 2026 with the averaged-acquisition scoring (ROADMAP D-036). **Not yet run on Della by whoever wrote this section**: the differences below are the ones known from the scripts, so check each on the first job.

- **Paths.** Della's scratch is `/scratch/gpfs/$USER`, not `/scratch/network/$USER`. The job scripts take the environment from `NEUROSIM_ENV`, and Slurm passes the submitting shell's variables to the job, so set it once per login: `export NEUROSIM_ENV=/scratch/gpfs/$USER/conda_envs/neurosim`.
- **Partition.** The scripts ask for Adroit's `all`. Options on the `sbatch` command line override the script's, so add `--partition=<name>` with Della's CPU partition (`sinfo -s` lists the names; `cpu` is expected).
- **Environment** (once, on a login node; `module avail anaconda3` shows the versions):

```bash
module load anaconda3/<version>
conda create -y -p /scratch/gpfs/$USER/conda_envs/neurosim python=3.11
/scratch/gpfs/$USER/conda_envs/neurosim/bin/pip install -e ".[recon,dev]"
```

- **The 8 subjects and their decoding tables** (from the repository root; each array task is one subject, about 20 to 30 min on 32 cores), for the demo and for the three single-change tests of ROADMAP D-037. Every line is independent of the others, so any subset can be submitted:

```bash
export NEUROSIM_ENV=/scratch/gpfs/$USER/conda_envs/neurosim
P=cpu   # Della's CPU partition, from sinfo -s
sbatch --partition=$P scripts/adroit/unit_tests.slurm

for name in demo ct_delays 1mhz fine_ct; do
  out=outputs/sim3d_$name
  jid=$(sbatch --parsable --partition=$P --array=0-7 scripts/adroit/sim3d_seeds.slurm configs/sim3d_$name.yaml $out)
  dep="--dependency=afterok:$jid"
  sbatch --partition=$P $dep scripts/adroit/decode_sim3d.slurm $out
  sbatch --partition=$P $dep scripts/adroit/decode_sim3d.slurm $out decoding_averaged --lab configs/lab_averaged.yaml
  sbatch --partition=$P $dep scripts/adroit/decode_sim3d.slurm $out decoding_control --control
  sbatch --partition=$P $dep scripts/adroit/decode_sim3d.slurm $out decoding_averaged_control --lab configs/lab_averaged.yaml --control
  sbatch --partition=$P $dep scripts/adroit/decode_sim3d.slurm $out decoding_long --lab configs/lab_long_acquisition.yaml
  # The same two under folds that keep time together: the scores to quote for any decoder
  # that looks at more than one image (ROADMAP D-039).
  sbatch --partition=$P $dep scripts/adroit/decode_sim3d.slurm $out decoding_averaged_blocks --lab configs/lab_averaged.yaml --fold-scheme blocks --n-folds 3
  sbatch --partition=$P $dep scripts/adroit/decode_sim3d.slurm $out decoding_long_blocks --lab configs/lab_long_acquisition.yaml --fold-scheme blocks --n-folds 3
  if [ $name = 1mhz ]; then  # 12 dB less blood echo at 1 MHz, which the simulator does not model (ROADMAP D-038)
    sbatch --partition=$P $dep scripts/adroit/decode_sim3d.slurm $out decoding_averaged_minus12db --lab configs/lab_averaged_minus12db.yaml
  fi
done

# Noise-free reconstruction methods and the CT-predicted operator's mismatch, subject 0,
# with the full CT model and with its delays only:
for name in demo ct_delays; do
  sbatch --partition=$P --array=0 scripts/adroit/recon3d_control.slurm configs/sim3d_$name.yaml outputs/recon3d_$name
done
```

Each run directory then holds `decoding.json`, `decoding_averaged.json`, `decoding_control.json`, `decoding_averaged_control.json` and `decoding_long.json` (the long acquisition with the images kept apart, for the filtered decoder of D-038; the 1 MHz directory also `decoding_averaged_minus12db.json`). The decoding jobs take minutes and only read the runs, so they can be submitted again after a code change without simulating again; each job's printed table is in its `slurm-neurosim-decode-<id>.out`, and the reconstruction tables in `slurm-neurosim-recon3d-control-<id>_0.out`. If the demo's 8 subjects were already run into another directory (for example `outputs/sim3d_seeds`), drop `demo` from the first loop.

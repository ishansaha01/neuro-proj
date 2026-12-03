# Environment of neurosim jobs on Princeton Adroit (sourced by the job scripts here).
# The conda environment lives on scratch (home is only about 10 GB); override with
# NEUROSIM_ENV. Run job scripts from the repository root: sbatch scripts/adroit/<job>.slurm
export NEUROSIM_ENV="${NEUROSIM_ENV:-/scratch/network/$USER/conda_envs/neurosim}"
export PATH="$NEUROSIM_ENV/bin:$PATH"
export PIP_CACHE_DIR="/scratch/network/$USER/caches/pip"
# numba and BLAS use the cores Slurm gave the job, not the whole node.
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

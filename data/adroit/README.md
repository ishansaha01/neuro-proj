# Raw data from Adroit

Raw outputs of this repository's simulator runs on Princeton's Adroit cluster, as of 6 December 2026: operators, exported subjects, simulations, skull-speed fits, diffusion priors and Slurm logs. The code, the small result files and the figures are in the rest of the repository; [`results/README.md`](../../results/README.md) maps each output folder to its experiment.

| Folder | Source checkout on Adroit | Commit at snapshot |
|---|---|---|
| `neuro-proj-outputs/` | `neuro-proj/outputs` | 7d4dc64 |
| `neuro-proj-speedprior-outputs/` | `neuro-proj-speedprior/outputs` | b26152a |

Every output stores the config, seed and git commit that produced it (in its `result.json`, `meta.json` or HDF5 attributes), so it can be regenerated from the main repository. `neuro-proj-speedprior-outputs/guide_speed/seed1_skull_basis/` and `seed2_skull_basis/`, with their Slurm logs, were added on 7 December 2026: experiment 11b on subjects 1 and 2, run at b26152a. `cancelled_jobs/` holds the Slurm records of jobs cancelled on 6 December 2026 so they can be resubmitted as they were.

Large arrays: `op_*.npy` are 4,913 x 4,913 power Doppler operators (float32, 96 MB) of the 17 x 17 x 17 mm, 1 mm voxel grid; `run3d.h5` files are the simulated acquisitions.

# Next steps: handover of the skull-speed work (6 Dec 2026)

This file is for whoever picks up branch `feat/speed-prior` ([PR #3](https://github.com/ishansaha01/neuro-proj/pull/3)) after it is merged. It covers four things:
- what is still running on Adroit (experiment 13);
- how to collect and judge it;
- how to record it;
- what comes next.

The science is in [PLAN-skull-speed.md](PLAN-skull-speed.md): every experiment's design, its pre-registered criteria and its result. The decisions are in [../ROADMAP.md](../ROADMAP.md) (D-033 to D-035 and the change log). Read [../CLAUDE.md](../CLAUDE.md) before changing anything: thresholds are fixed before a run and never loosened, and every change gets a ROADMAP change-log entry.

## Where things stand

| Experiment | Question | Result |
|---|---|---|
| 8a | Can the images recover the skull's hidden sound speed (subject 0)? | Yes: PSF correlation 0.47 → 0.94; noise-free MAP R² 0.60 (CT formula) → 0.78 |
| 9 | Does 8a generalise to subjects 1 and 2? | Yes: 0.90 and 0.94; MAP R² 0.86 and 0.85 |
| 10 | Does knowing the blood volume improve the skull? | No (0.92 to 0.93): blood-side diffusion for the skull is dropped |
| 11 | Learned speed prior (diffusion, given the CT), guided by the images | Fails (0.46): the proximal steps moved the map only 2 to 4 m/s |
| 11b | The same, with 8a's preconditioned step | Works (0.801) from the real CT; images add +0.33; noise-free MAP R² 0.778 (8a: 0.775) |
| 12 | Is diffusion reconstruction of blood limited by its noise level? | Partly: the average map is fixed (map r 0.48 → 0.84), R² is not (0.14 to 0.24 against the MAP's 0.78 to 0.86); the MAP stays |
| **13** | Does a Wiener data step or more samples fix diffusion's per-frame texture? | **Running** |

## Running now

### Experiment 13: a Wiener data step and more samples for diffusion

- **Jobs:** 3511412 (`neurosim-dps13-gaussian16`, 13a), 3511413 (`isotropic4`, 13b), 3511414 (`isotropic16`, 13c). Partition `gpu`, 1 h limit each; every job runs subjects 0, 1 and 2 in turn (`scripts/recon3d_dps.py --noise-level evidence --update <gaussian|isotropic> --samples <16|4>`, at commit e14aca8; the `sbatch --wrap` command is in the ROADMAP entry's commit).
- **Outputs:** `outputs/dps_exp13/<config>/seed<n>/dps_scores.json` (each row's panel now includes `roughness` and `image_spread`, and a truth reference row), volumes `dps_skull_das_<row>.npy`, logs `outputs/dps_exp13/slurm-neurosim-dps13-<config>-<id>.out`.
- **Criteria:** PLAN-skull-speed.md, "Step 5, experiment 13":
  - **13a:** diffusion's excess spread (over the truth's 0.86) falls by at least 40% from experiment 12's (1.52, 0.98, 1.05) on every subject.
  - **13b:** diffusion's roughness falls below the MAP's (1.76, 1.51, 1.43) on 2 of 3 subjects.
  - **13c (the verdict):** experiment 12's criteria. Recipe fixed if R² is within 0.075 of the MAP's on each subject. Diffusion improves on the MAP under D-034's rule on 2 of 3 subjects.
- **What experiment 12 showed** (figure `outputs/figures/experiment12_diffusion_vs_map.png` on the Mac): diffusion's task-average map is nearly right, and it tracks each frame's response strength. Each single frame, though, carries its own speckle-like texture away from the response, which R² (every voxel of every frame) punishes.
- **If 13c passes:** add a D entry making the passing recipe the default of `recon3d_dps.py`, then build the joint skull-and-blood sampler.
- **If 13a explains the spread but 13c still fails:** try more samples, or score the frames' posterior mean differently.
- **If nothing passes:** the remaining fix is the shared-baseline model `x_k = baseline + a_k · pattern` (next steps).

## How to collect and record a result

1. Check the jobs: `ssh adroit 'sacct -X -j <ids> -o JobID,State,Elapsed'`. A failed job's cause is at the end of its slurm log.
2. Read the result files listed above and judge them against the pre-registered criteria only.
3. Write a `**Result (...)**` paragraph and table under the experiment's section in PLAN-skull-speed.md. Follow the earlier experiments' format: job ids, commit, run time, the verdict in bold, then a short "Reading".
4. Add a change-log entry at the top of ROADMAP.md section 3: what, why, files, evals affected.
5. Commit (one logical change, short message) and push.
6. Copy the small outputs (JSON, logs, `speeds.npz`) to `outputs/` on the Mac with `scp`. Leave the operators (93 MB each) on Adroit unless needed.

## Data (Google Drive, not GitHub)

Generated data (`outputs/`, ignored by git) is copied to a private Google Drive folder with rclone. `scripts/push_outputs.sh` does the copy. It only adds or updates files, never deletes, then checks every file's checksum and writes a `MANIFEST.txt` (host, time, commit, sizes).

| On Drive (`neurosim-drive:neurosim-data/`) | Copied from |
|---|---|
| `mac/` | the Mac's `~/neuro-proj/outputs` |
| `adroit-main/` | Adroit `/scratch/network/is1893/neuro-proj/outputs` (subject 0, the blood prior) |
| `adroit-speedprior/` | Adroit `/scratch/network/is1893/neuro-proj-speedprior/outputs` (this branch's results) |

- **Setup, once per account:**
  1. Install rclone on the Mac.
  2. Run `rclone config create neurosim-drive drive scope=drive.file`. It opens a Google sign-in. `drive.file` lets rclone see only the files it creates.
  3. Copy `~/.config/rclone/rclone.conf` to the same path on Adroit (rclone is already installed there).
- **After new results:** run the script again on the machine that has them. Only changed files are sent.
- **To fetch:** `rclone copy neurosim-drive:neurosim-data/<copy>/<dir> outputs/<dir>`, then share the Drive folder with whoever takes over.
- **Adroit's `/scratch` is purged when files go unused,** so Drive is the lasting copy.

## Adroit setup for this branch

- **Data** (shared, from the main checkout): `/scratch/network/is1893/neuro-proj/outputs/`.
  - `recon3d/seed0`: subject 0's exported operators.
  - `sim3d/run3d.h5`: subject 0's run.
  - `prior3d/{prior3d.pt,dataset.npz}`: the blood prior and its training volumes.
- **Code and this branch's outputs:** `/scratch/network/is1893/neuro-proj-speedprior`. It is a git checkout of `feat/speed-prior` (currently at 7499d53).
  - Subjects 1 and 2: `outputs/subjects/seed{1,2}/`.
  - Speed prior: `outputs/speed_prior/speed_prior.pt`.
  - Results: `outputs/{refine_speed,guide_speed,dps_evidence,fisher_speed}/`.
- **Syncing code:** so far, commits have reached Adroit as a git bundle from the Mac:

  ```bash
  git bundle create /tmp/x.bundle <adroit HEAD>..feat/speed-prior
  scp /tmp/x.bundle adroit:/scratch/network/is1893/
  ssh adroit 'cd /scratch/network/is1893/neuro-proj-speedprior && git fetch /scratch/network/is1893/x.bundle feat/speed-prior && git merge --ff-only FETCH_HEAD'
  ```

  After the merge, do the same with `main` (or check `main` out there). Don't change the checkout while a job that imports from it is starting.
- **Partitions** (seen 5–6 Dec):
  - `gpu`: 4 A100, 8 MIG slices, 2 A40.
  - `all`: start estimates of many hours.
  - `class`: idle nodes, but at most 32 CPUs and 2 running jobs per user. Good for scoring jobs (`-p class -t 00:40:00`).
  - `cloud`: not permitted for this account.

  Do not move pending jobs between partitions with `scontrol`; submit to the right partition instead.
- **Login:** SSH uses connection sharing. If `ssh adroit` fails with BatchMode, run `ssh adroit true` in a terminal to log in again (password and Duo).

## Next steps after these two

1. **Joint skull-and-blood sampler**, only if experiment 12 shows diffusion beats the MAP. This is BlindDPS-style posterior sampling with two priors (speed given CT, blood volume) and the physics (`recon.skull_speed3d.frozen_operator`) in the likelihood.
   - Early, high-noise steps: integrate the blood out (8a's evidence), which is stable and handles the skull/blood gain ambiguity.
   - Late steps: sample it jointly.
   - Its gain is blood maps whose uncertainty includes the skull's. Experiment 10 says it will not improve the skull itself.
2. **Remove the remaining oracles from the skull fit:**
   - the hidden field's correlation length and `r2` (8a's prior; 11b's step basis);
   - the idealised CT (true density, absorption and outline).

   Without both, nothing carries over to real skulls.
3. **Show the gain with noise.** Single noisy images reconstruct equally badly with every operator, the true one included (R² about 0.01). Pooled or averaged noisy reconstructions are needed before a better skull can show there.

## Open items

1. **Speed-prior training keeps the last weights.** The held-out loss at the lowest noise level was best at step 11 000 and rose after it. Keep the best held-out checkpoint in `scripts/train_speed_prior.py` before retraining.
2. **`recon.evidence_torch.fit_signal_noise` fails on noise-free images:** a Cholesky error as the fitted noise goes to zero (run B3). Noisy-image runs are unaffected.
3. **PSF correlation is not the whole story.** In three cases an operator with a lower PSF correlation reconstructs better:
   - the CT formula;
   - 8a against the σ = 1 mm reference;
   - experiment 10's oracles.

   Find what the reconstruction uses that the PSF score misses (the gain pattern over voxels is a candidate).
4. **Experiment 10's oracles had not converged** after 3 ray updates (still rising). A longer run could edge past 8a; it would not change the verdict.
5. **The CT-predicted operator is 135 to 218 times too dim** (D-034, about 22 dB of extra skull attenuation). This is still an open simulator question.
6. **Experiment 9's fits pass the true skull's evidence** (by about 10 per image). Experiment 10 points to the training heads' blood prior as the cause; a blood prior closer to the subject would test it.

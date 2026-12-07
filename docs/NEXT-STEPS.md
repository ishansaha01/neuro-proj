# Next steps: handover of the skull-speed work (6 Dec 2026)

This file is for whoever picks up branch `feat/speed-prior` ([PR #3](https://github.com/ishansaha01/neuro-proj/pull/3)) after it is merged. It covers four things:
- what is still running on Adroit (experiment 14);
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
| **14** | Can the skull fit do without the simulator's prior hyperparameters (correlation length, r²)? | **Running** (9 GPU jobs, subject 0; see below) |
| 15 | Does the fitted skull's gain show through the run's noise? | Yes, once the images are pooled (D-037): pooled map r 0.71–0.76 for the fitted skull, equal to the true skull's, against 0.46–0.73 for the CT formula; per-image MAPs could not show it |
| 16 | Does the skull fit survive data from wave physics (k-Wave) instead of its own bent rays? | Pre-registered (D-038); stage 0 then 1,024 GPU runs, see below |
| 13 | Does a Wiener data step or more samples fix diffusion's per-frame texture? | No: 16 samples cut the image-to-image spread 60–66% and lift R² to 0.33–0.48, but the texture stays (R² still 0.40–0.43 below the MAP); the Wiener step makes it rougher. The MAP stays |

## Running now

### Experiment 16: the skull fit on full-wave data (D-038)

- **What:** subject 0's true head through k-Wave, one 3D simulation per element (1,024), as the truth behind the images; 8a's fit unchanged; scored against the full-wave operator.
- **Order:** stage 0 (the reference, 4 elements, E-FUS-038 and E-FUS-039 on a GPU) is a gate. Then 32 array tasks of 32 elements (about 36 A100-hours on the shared `gpu` partition), the assembly and full-wave subject (`scripts/adroit/fullwave_subject.slurm`), the fit (`refine_speed.slurm` with `SUBJECT` and `RUN`) and the scores.
- **Checkout:** `/scratch/network/is1893/neuro-proj-fullwave`, a worktree at the pre-registration commit, so experiment 14's queued jobs keep theirs.
- **Outputs:** `outputs/fullwave/stage0/compare.json`; `outputs/fullwave/seed0/{elements_*.npz,reference.npz,greens.npy,subject/,run3d.h5}`.
- **Criteria:** PLAN-skull-speed.md, "Step 5, experiment 16" (16a closes half the gap to the ray ceiling; 16b hidden-speed correlation ≥ 0.5; 16c R² +0.05 over the CT formula).

### Experiment 14: the skull fit without the simulator's prior hyperparameters

- **Jobs:** 3511523 to 3511531 (`neurosim-ex14-l<mm>-r<r2>`), partition `gpu`, about 2 h each. 8a's recipe on subject 0 with `--noise signal --hold-out`, on the grid correlation length 1.5 / 3 / 6 mm × `r2` 0.8 / 0.5 / 0.2, at commit b26152a.
- **Outputs:** `outputs/refine_speed/exp14/l<mm>_r<r2>/result.json` (`scores.final.operator.psf_correlation`; `scores.final.held_out.signal_noise.log_evidence`, the data-only choice; `hidden_correlation`), logs `outputs/refine_speed/slurm-neurosim-ex14-*.out`.
- **Criteria:** PLAN-skull-speed.md, "Step 5, experiment 14".
  - **14a:** all nine reach PSF ≥ 0.90.
  - **14b, the verdict:** the grid point with the highest held-out evidence reaches ≥ 0.90 and is within 0.02 of the grid's best PSF.
- **If 14b passes:** add a D entry making the held-out-evidence choice part of 8a's recipe, then repeat on subjects 1 and 2.
- **If it fails:** the hyperparameters stay an oracle. Next is a finer grid or fitting them by evidence along with `z`.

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

## Next steps

1. **Diffusion for the blood is on hold.** Experiments 12 and 13 did not make it competitive with the Gaussian MAP through a fitted skull. Its one open direction is the operator's remaining error in the data step's noise (PLAN-skull-speed.md, experiment 13's reading). A joint skull-and-blood sampler (BlindDPS-style) is planned only if that makes diffusion beat the MAP. Experiment 10 already says it would not improve the skull itself.
2. **Remove the remaining oracles from the skull fit:**
   - the hidden field's correlation length and `r2` (8a's prior; 11b's step basis);
   - the idealised CT (true density, absorption and outline).

   Without both, nothing carries over to real skulls.
3. **Done (6 Dec): the gain shows with noise when the images are pooled** (experiment 15, D-037). Next would be a prior built for task responses instead of the blood-volume covariance (half-maximum Dice is still low on subject 2), and the pooled reconstruction for experiment 14's settings once chosen.

## Open items

1. **Done (6 Dec): speed-prior training keeps the best weights.** `train_speed_prior` returns the averaged weights of the evaluation with the lowest mean held-out loss, and the checkpoint records `best_step`. Only a retraining changes `speed_prior.pt`: the current file still holds the last weights.
2. **Done (6 Dec): `fit_signal_noise` on noise-free images.** The evidence has no maximum there (it grows as the noise goes to zero). The fit now raises a ValueError saying so, and `refine_skull_speed3d.py` refuses `--images clean --noise signal`.
3. **PSF correlation is not the whole story.** In three cases an operator with a lower PSF correlation reconstructs better:
   - the CT formula;
   - 8a against the σ = 1 mm reference;
   - experiment 10's oracles.

   Find what the reconstruction uses that the PSF score misses (the gain pattern over voxels is a candidate).
4. **Experiment 10's oracles had not converged** after 3 ray updates (still rising). A longer run could edge past 8a; it would not change the verdict.
5. **The CT-predicted operator is 135 to 218 times too dim** (D-034, about 22 dB of extra skull attenuation). This is still an open simulator question.
6. **Experiment 9's fits pass the true skull's evidence** (by about 10 per image). Experiment 10 points to the training heads' blood prior as the cause; a blood prior closer to the subject would test it.

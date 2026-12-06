# Next steps: handover of the skull-speed work (6 Dec 2026)

This file is for whoever picks up branch `feat/speed-prior` ([PR #3](https://github.com/ishansaha01/neuro-proj/pull/3)) after it is merged. It covers four things:
- what is still running on Adroit;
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
| **11b** | The same, with 8a's preconditioned step | **Running** |
| **12** | Is diffusion reconstruction of blood limited by its noise level? | **Running** |

## Running now

### Experiment 11b: guided speed prior with a preconditioned step

- **Jobs:** guided sampling 3511198 (partition `gpu`, A100, started 6 Dec 11:02, limit 5.5 h, expected about 3.5 h). Scoring 3511199 (`class`) starts when it succeeds.
- **Command:** `OUT_NAME=skull_basis EXTRA_ARGS="--step-basis skull --steps 6 --evaluations 30 --refreeze-every 2" sbatch -t 05:30:00 scripts/adroit/guide_speed.slurm`, at commit 97c761b.
- **Outputs:**
  - `outputs/guide_speed/skull_basis/`: `result.json`, `speeds.npz`, `op_{start,prior_mean,final}.npy`, then `recon_scores.json` from the score job.
  - Logs in `outputs/guide_speed/slurm-neurosim-{guide,score}-<id>.out`.
- **Criteria:** in PLAN-skull-speed.md, section "Step 5, experiment 11b".
  - **Works** at a final PSF correlation of 0.79 or more (`scores.final.operator.psf_correlation`). **Partial** from 0.6 to 0.79; **fails** below 0.6.
  - **The images add to the prior** if final PSF ≥ `prior_mean` PSF + 0.10.
  - **The diagnosis holds** if step 0's `move_rms` ≥ 0.14.
- **Seen so far (interim, not a verdict):**
  - Step 0's `move_rms` is 0.161, above the 0.14 bar, so the diagnosis criterion is met.
  - In that step the hidden-speed correlation rose from 0.05 to 0.36, and the skull RMS error fell from 301 to 259 m/s.
- **If it works:** the learned prior replaces 8a's oracle Gaussian. The next step is removing the remaining oracle, the step basis's correlation length and `r2` (see "Open items").
- **If the steps move but the map returns to the prior's mean** (anchor evidence flat between steps): the prior is overconfident (spread about 70 m/s against an error of about 300). Retrain with the best held-out checkpoint (open item 1), or temper the prior.

### Experiment 12: diffusion reconstruction at the evidence's noise level

- **Jobs:** 3511231 (subject 0), 3511232 (subject 1), 3511233 (subject 2). Partition `gpu`, 1 h limit, a few minutes each; they were waiting for a GPU at the time of writing.
- **Command:** `sbatch --output=outputs/dps_evidence/slurm-%x-%j.out scripts/adroit/recon3d_dps.slurm <subject dir> <prior3d.pt> --prior-data <dataset.npz> --series skull_das --noise-level evidence --out outputs/dps_evidence/seed<n>/dps_scores.json --operators fitted=<fitted op_final.npy>`, at commit 7499d53.
  - The fitted operators: subject 0, `outputs/refine_speed/signal/op_final.npy` (8a); subjects 1 and 2, `outputs/refine_speed/seed<n>_signal/op_final.npy` (experiment 9).
- **Outputs:** `outputs/dps_evidence/seed<n>/dps_scores.json`. It has a panel (`r2`, `map_correlation`, `rank_correlation`, `half_max_dice`, `peak_error_mm`, `centroid_error_mm`) for these rows:
  - prior only;
  - oracle;
  - CT-guided MAP and diffusion;
  - `fitted` MAP and diffusion.
- **Criteria:** in PLAN-skull-speed.md, section "Step 5, experiment 12", on the `fitted` rows, comparing diffusion with the MAP in the same file.
  - **Recipe fixed:** diffusion R² within 0.075 of the MAP's on each subject.
  - **Diffusion improves on the MAP** on a subject when all of the following hold:
    - none of R², map r, rank r and Dice is lower by more than 0.02;
    - the centroid error is not more than 1 mm worse;
    - at least one of the four scores is higher by 0.05 or more.

    It has to improve on 2 of the 3 subjects to count.
- **Reference:** the old recipe gave diffusion R² 0.166 against the MAP's 0.775 on subject 0. The diagnosis is the table in the experiment 12 section.
- **If the recipe is fixed:** add a D-036 that makes `--noise-level evidence` the default of `recon3d_dps.py`, superseding D-034's noise rule.
- **If diffusion also beats the MAP:** build the joint skull-and-blood sampler (next section). Otherwise the Gaussian MAP stays the reconstruction.
- **Can run locally:** about 10 minutes per subject on the Mac (MPS). Subject 0's data is already in `/Users/ishansaha/neuro-proj/outputs/`. Subjects 1 and 2 need `outputs/subjects/seed<n>/recon3d/` (553 MB each) and their `op_final.npy` copied over. MPS and CUDA samples are not byte-identical, so register one run, not a mix.

## How to collect and record a result

1. Check the jobs: `ssh adroit 'sacct -X -j <ids> -o JobID,State,Elapsed'`. A failed job's cause is at the end of its slurm log.
2. Read the result files listed above and judge them against the pre-registered criteria only.
3. Write a `**Result (...)**` paragraph and table under the experiment's section in PLAN-skull-speed.md. Follow the earlier experiments' format: job ids, commit, run time, the verdict in bold, then a short "Reading".
4. Add a change-log entry at the top of ROADMAP.md section 3: what, why, files, evals affected.
5. Commit (one logical change, short message) and push.
6. Copy the small outputs (JSON, logs, `speeds.npz`) to `outputs/` on the Mac with `scp`. Leave the operators (93 MB each) on Adroit unless needed.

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

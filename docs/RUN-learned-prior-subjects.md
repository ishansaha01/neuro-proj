# Running experiment 11b (learned skull prior) on more subjects

Experiment 11b fits a subject's skull sound speed with the learned diffusion prior, given its CT, guided by its power Doppler images (`scripts/guide_skull_speed3d.py --step-basis skull`; `docs/PLAN-skull-speed.md` experiment 11). It first ran on subject 0 (job 3511198, 3 h 23 min on an A100). These steps repeat it for any other subject. Subjects 1 and 2 were submitted this way on 6 December 2026 (fits 3512229 and 3512231, scoring 3512233 and 3512234).

Run every command on Adroit from `/scratch/network/$USER/neuro-proj-speedprior`, the checkout at commit b26152a that ran subject 0. A job imports the code from the folder it was submitted from (`PYTHONPATH=$SLURM_SUBMIT_DIR/src`) when it starts, not when it is submitted. So do not pull, check out or rsync into that folder while any of these jobs is waiting or running.

## 1. Check the inputs exist

| Input | Path | Made by |
|---|---|---|
| The subject's simulation and exported operators | `outputs/subjects/seed<N>/run/run3d.h5` and `outputs/subjects/seed<N>/recon3d/` | `scripts/adroit/subject3d.slurm` |
| The learned speed prior | `outputs/speed_prior/speed_prior.pt` | the experiment 11 training run |
| The blood-volume prior's training data | `/scratch/network/$USER/neuro-proj/outputs/prior3d/dataset.npz` | `scripts/adroit/prior3d.slurm` |

```bash
cd /scratch/network/$USER/neuro-proj-speedprior
N=1
ls outputs/subjects/seed$N/run/run3d.h5 outputs/subjects/seed$N/recon3d/op_skull_das.npy outputs/speed_prior/speed_prior.pt
```

If the subject is missing, export it first. This takes about 2 hours on 32 CPU cores:

```bash
SEED=$N sbatch scripts/adroit/subject3d.slurm
```

## 2. Submit the fit and its scoring

`guide_speed.slurm` defaults to experiment 11's settings (12 steps of 8 evaluations, voxel basis). Experiment 11b needs all four flags below. The scoring job waits for the fit and runs only if it succeeds.

```bash
N=1
OUT=outputs/guide_speed/seed${N}_skull_basis
FIT=$(SEED=$N OUT_NAME=seed${N}_skull_basis \
  EXTRA_ARGS="--steps 6 --evaluations 30 --refreeze-every 2 --step-basis skull" \
  sbatch --parsable scripts/adroit/guide_speed.slurm)
SEED=$N sbatch --dependency=afterok:$FIT --output=outputs/guide_speed/slurm-%x-%j.out \
  scripts/adroit/score_operators.slurm $OUT/recon_scores.json \
  $OUT/op_start.npy $OUT/op_prior_mean.npy $OUT/op_final.npy
```

`score_operators.slurm` takes plain operator paths. It names each row after its file (`op_final.npy` gives `final`) and always adds the subject's true and CT-exported operators. Do not pass `NAME=PATH`: the job would fail.

Repeat with `N=2` and so on, one fit per subject.

## 3. Cost and waiting

- **Run time:** about 3.4 hours on one A100 per subject. Each of up to 180 L-BFGS evaluations rebuilds the 4,913 × 4,913 operator through the current skull and its evidence over all 120 images, about 55 s each. On top of that, rays are re-traced 3 times and 3 maps are scored.
- **Queue:** the `gpu` partition is shared, and Adroit ran at most two of these jobs at a time. Priority drops with recent use, so a fit can wait hours behind other users. `squeue -u $USER --start` gives Slurm's estimate. `scontrol top` is not allowed on Adroit; to let these jobs go first, cancel or hold your own other GPU jobs.
- **Jobs cancelled on 6 December 2026** to make room are recorded in `outputs/cancelled_jobs/<jobid>.txt` (`scontrol show job` output). Resubmit them from their `Command=` and environment there.

## 4. Check the result

```bash
squeue -u $USER
sacct -j <fit>,<score> -X -o JobID,JobName%16,State,Elapsed
tail outputs/guide_speed/slurm-neurosim-guide-<fit>.out
python -c "import json; r = json.load(open('$OUT/result.json')); print(r['scores']['final'])"
```

The fit writes `result.json` (PSF correlation, hidden-speed correlation and RMS error of the start, prior-mean and final maps), `speeds.npz` (true, CT-visible, CT-formula start, prior mean and final speed maps) and `op_start.npy`, `op_prior_mean.npy`, `op_final.npy`. The scoring writes `recon_scores.json` (blood-flow R² of the MAP through each operator, noise-free and noisy).

For comparison, subjects 0 to 2 scored as follows (subject 0: job 3511198; subjects 1 and 2: jobs 3512229 and 3512231):

| Subject | Map | Skull RMS error | Hidden r | PSF correlation | Blood-flow R² (noise-free) |
|---|---|---|---|---|---|
| 0 | CT formula start | 344 m/s | −0.06 | 0.41 | 0.53 |
| 0 | Final (11b) | 233 m/s | 0.54 | 0.80 | 0.78 |
| 1 | CT formula start | 355 m/s | 0.00 | 0.57 | 0.74 |
| 1 | Final (11b) | 218 m/s | 0.36 | 0.89 | 0.84 |
| 2 | CT formula start | 425 m/s | 0.05 | 0.38 | 0.65 |
| 2 | Final (11b) | 220 m/s | 0.55 | 0.88 | 0.77 |

## 5. Copy it back and draw the figures

On the Mac, from the repository root:

```bash
N=1
O=/Users/ishansaha/neuro-proj/outputs
mkdir -p $O/guide_speed/seed${N}_skull_basis
scp "adroit:/scratch/network/is1893/neuro-proj-speedprior/outputs/guide_speed/seed${N}_skull_basis/*" \
  $O/guide_speed/seed${N}_skull_basis/
```

The Gaussian-prior fit of the same subject (experiment 9) is `refine_speed/seed${N}_signal` (`hidden.npy`, `op_final.npy`). The subject folder is `outputs/subjects/seed${N}/recon3d` and the run `outputs/subjects/seed${N}/run/run3d.h5`. Copy those too if they are not on the Mac yet. Then draw the skull and blood-flow animations, with the labels of subject 0's figures:

```bash
L=$O/guide_speed/seed${N}_skull_basis
G=$O/refine_speed/seed${N}_signal
OUT=results/figures/subject_results/subject$N
CTO="CT only (standard formula)"
LRN="CT + learned prior fitted to images (main result)"
GAU="Oracle upper bound (ideal start, true prior)"
PYTHONPATH=src python scripts/animate_skulls3d.py --seed $N --no-ct-visible --speeds $L/speeds.npz \
  --maps "$CTO=$L/speeds.npz:start" "$LRN=$L/speeds.npz" --hidden "$GAU=$G/hidden.npy" \
  --main "$LRN" --out $OUT/skull
PYTHONPATH=src python scripts/animate_recon3d.py --seed $N \
  --subject $O/subjects/seed$N/recon3d --run $O/subjects/seed$N/run/run3d.h5 \
  --prior-data $O/prior3d/dataset.npz \
  --operators "$CTO=$L/op_start.npy" "$LRN=$L/op_final.npy" "$GAU=$G/op_final.npy" \
  --main "$LRN" --out $OUT/blood
```

The skull figure's scores must match `result.json` and the blood figure's R² must match `recon_scores.json`. If either differs, a file was mixed up between subjects; both scripts refuse speed maps of the wrong grid but not of the wrong subject.

# Handoff: state of the work on 4 Dec 2026, and what to do next

> **Update, 6 Dec 2026.** This file was written on 4 Dec without knowledge of the branch
> `feat/speed-prior`, which has since been merged into this one (branch
> `feat/combined-decoding-speed-prior`; ROADMAP change log, 6 Dec). Three things below are
> out of date because of it:
> - **Decision numbers.** What this file calls D-036, D-037 and D-038 were D-035, D-036 and
>   D-037 when it was written; D-035 is now the skull-speed decision of `feat/speed-prior`.
> - **"Estimating the skull from the ultrasound data works: No"** (section 0) and all of
>   **section 4.2** are about the 2D image-criterion calibration only. In 3D, D-035's
>   evidence-based fit with a speckle-noise model recovers the skull on three subjects
>   (`docs/PLAN-skull-speed.md`, experiments 8 and 9). Build on that; do not spend time on
>   section 4.2 unless the 2D pipeline is going into the write-up.
> - **The most useful next experiment is new:** score D-035's refined skull operators with
>   measurement noise under the averaged acquisition of D-036. Its results so far are mostly
>   noise-free, and the averaging results here use only the CT and true skull models.
> - **The averaged decoding scores quoted below are too high.** They were scored with folds
>   dealt at random, which leaks between neighbouring images once a decoder averages over
>   several (pure noise scores +0.41 that way). With block-wise folds the reduced-run numbers
>   of sections 3.1 and 3.5 fall from 0.55-0.84 to 0.16-0.38: averaging still helps, by about
>   half as much. Section 4.1 is done; see ROADMAP D-039 and its change-log entry, and quote
>   only `--fold-scheme blocks` scores for averaged or filtered decoders.
> - `recon.volume_inverse.operator_mismatch` no longer exists; `scripts/recon3d_control.py`
>   prints `recon.metrics.operator_agreement` instead (same three quantities).

Written by Claude at the end of a one-day working session with a team member, for whoever
takes over. Read this first, then `ROADMAP.md` (its change log has every number quoted here,
newest first) and `CLAUDE.md` (the working rules: one eval per physics claim, a source for
every number, a change-log entry for every change).

Branch: **`feat/averaged-decoding`**, four commits on top of `main` (`6590788`). Nothing on
`main` was touched. Nothing has been merged.

---

## 0. The one-page version

**What the project is.** A simulator (`neurosim`) of a head, a CT scanner and a functional
ultrasound probe, built to test whether a CT scan of the skull plus a diffusion prior can
recover brain activity imaged through the skull. Since 3 Dec the stated goal is to generate
*decoding* datasets for an ultrasound brain-computer interface (ROADMAP D-029, D-030).

**Where the science stands, honestly.**

| Claim | Status |
|---|---|
| The simulator is trustworthy as a test bed | Mostly: 70 of 83 physics evals pass, 13 fail and are documented. Never compared with real data. |
| CT correction recovers the image | Partly. 2D, 8 scenes: correlation with true CBV 0.07 uncorrected, 0.44 CT timings, 0.61 calibrated, 0.72 true timings, 0.90 no skull. |
| The diffusion prior adds to that | No. Within 0.03 of classical deconvolution in 2D. In 3D it is near-perfect with the true operator (0.99) and useless with the CT-predicted one (0.03). |
| Estimating the skull from the ultrasound data works | No. Section 3.2: on the eval scenes the true skull is not even a local optimum of the calibration criterion. |
| Single images can be decoded | No. Speckle: 1.2 to 2.1 independent looks per image. |
| Averaged acquisitions can be decoded | Probably, but shown at full size on **one** subject only (0.81 to 0.91), and the cross-validation may flatter it (section 4.1). |

**What is waiting.** Every full-size number of this branch. The 8-subject runs of 2 Dec were
made on another machine and are gone, and this session had no machine able to run the 3D
simulation. Everything below marked "reduced run" is a plumbing check on a toy subject, not
a result. The cluster commands are ready (section 2).

**The three most useful next actions, in order:**
1. Run the cluster block of section 2 and fill in the tables.
2. Check the decoding scores with block-wise cross-validation (section 4.1) before quoting them.
3. Decide what to do about calibration (section 4.2), because it decides whether the original
   hypothesis can be rescued or the write-up is a diagnostic one.

---

## 1. What this branch adds

| Commit | What |
|---|---|
| `f9194f4` (D-036) | `scripts/decode_sim3d.py --lab <yaml>` scores saved 3D runs under other measurement settings without re-simulating (`recon.volume_metrics.lab_series`). Preset `configs/lab_averaged.yaml`: 1 s acquisition, 5x frame rate, 5-image trailing average. Every series also gets the condition-average map scores (`map_correlation`, `rank_correlation`, `half_max_dice`, `peak_error_mm`, `centroid_error_mm`). Della instructions in `scripts/adroit/README.md`. |
| `14d7a9d` (D-037) | Three single-change configs: `sim3d_ct_delays.yaml` (CT model by its travel times only: `RayBank.delay_only`, `VolumeRunConfig.ct_model_delays_only`), `sim3d_1mhz.yaml`, `sim3d_fine_ct.yaml` (0.5 mm box head and CT). an operator-mismatch diagnostic printed by `scripts/recon3d_control.py`. Job script `scripts/adroit/recon3d_control.slurm`. |
| `e5eaa15` (D-038) | `recon.metrics.filtered_response_r2` (the last 5 images kept apart: spatial readout, then a 5-tap filter), reported as `response_r2_filtered`. Presets `lab_long_acquisition.yaml` and `lab_averaged_minus12db.yaml`. `data.noise_lab.trailing_mean` shared by the lab and the decoder. |
| this commit | This file, and `handoff/explorations/`: the scratch scripts, configs and outputs behind every exploration quoted in the change log. They are **not** package code and are not covered by tests; delete the folder before merging if you want `main` clean. |

Decisions D-036, D-037 and D-038 are marked *Proposed* in the ROADMAP. They were written by
Claude; the team has not confirmed them. Each carries predictions written **before** any
full-size run; score the results against them and say plainly where they fail.

Unit tests: 918 pass. One fails, and fails the same way on untouched `main` in a Linux
workspace: `tests/unit/fus/test_noise.py::test_tissue_displacement_is_a_function_of_absolute_time`
(a last-digit floating-point mismatch, about 2e-16 relative, in an exact-equality assertion).
It is not caused by this branch. It probably passes on the Mac the project was developed on.

---

## 2. What to run on the cluster

Full instructions and the exact command block: **`scripts/adroit/README.md`, section "On
Della instead of Adroit"**. Summary:

1. Environment once: Python 3.11, `pip install -e ".[recon,dev]"` into a conda env on scratch;
   `export NEUROSIM_ENV=<that env>`.
2. One loop submits, for each of `demo`, `ct_delays`, `1mhz`, `fine_ct`: an 8-task array job
   (one subject per task, `configs/sim3d_<name>.yaml`, about 20 to 30 min on 32 cores each),
   then five or six decoding tables that depend on it.
3. Two more jobs export subject 0's operators and run the noise-free reconstruction methods,
   for `demo` and `ct_delays`.

**Known unknowns, check them on the first job:**
- The job scripts were written for Adroit. Nothing here has been run on Della. The scripts
  ask for partition `all`; pass `--partition=<Della's CPU partition>` (believed to be `cpu`,
  check `sinfo -s`). Scratch on Della is `/scratch/gpfs/$USER`.
- `sim3d_fine_ct.yaml` (0.5 mm head) has never run at full size. It is the one most likely to
  need more than the 48 GB / 3 h the job asks for.
- The decoding jobs only read saved runs and take minutes. After any code change, resubmit
  those; never the simulations.
- If you edit files on Windows before copying to the cluster, keep line endings as LF
  (`git config core.autocrlf false`), or the `.slurm` and `.sh` files break.

**What comes back, and what each table is for:**

| File (per `outputs/sim3d_<name>/`) | Reads as |
|---|---|
| `decoding.json` | The runs as simulated. For `demo` it should reproduce the 2 Dec table (decoding R^2 about 0.05 without a skull, about 0 through it). If it does not, stop and find out why. |
| `decoding_averaged.json` | The preset of D-036. The headline decoding numbers. |
| `decoding_control.json` | No measurement noise. Decoding must be 1.000 for every series. |
| `decoding_averaged_control.json` | The ceiling of the averaged decoder (0.876 on the reduced run): how much of the gap to 1 is the averaging lag, not noise. |
| `decoding_long.json` | Same acquisition, images kept apart: compare its `response_r2_filtered` with `response_r2` of `decoding_averaged.json`. |
| `decoding_averaged_minus12db.json` (1 MHz only) | The fair 1 MHz number (section 3.4). |
| `outputs/recon3d_<name>/seed0/` and its `slurm-*.out` | Operator mismatch (first lines) and the method tables, full CT model against delays only. |

**Sanity checks worth doing on the results:**
- `ct_delays` uses the same subjects as `demo`, seed for seed, and only changes the CT model.
  In `decoding.json` the columns for `skull_das`, `skull_true` and `clean_das` should be
  identical between the two; only `skull_ct` may differ. If others differ, the change leaked.
- In every table the `truth` row must be 1.000 for `response_r2` and `reconstruction_r2`.
- `fine_ct` is a different set of subjects (the head's random fields are drawn on its grid).
  Compare means over the 8, never subject by subject.

Then: write the numbers into the ROADMAP change log against the predictions of D-036, D-037
and D-038, tick or correct the milestone items, and refresh `results/README.md`, which is
still the 17 Nov 2D snapshot.

---

## 3. What was found on 4 Dec

All of this is in the ROADMAP change log with full numbers. The scripts are in
`handoff/explorations/`; each takes the repository path as its first argument and imports
the eval files, so it follows any change to them.

### 3.1 Averaging, and its cap (reduced run)
With the preset, decoding R^2 on a toy subject went from about 0 to 0.55 / 0.81 / 0.69 / 0.84
(uncorrected / CT-corrected / ideal / no skull). Single-image reconstruction R^2 stayed at
most 0.04. With the preset **and no noise**, decoding is 0.876 for every series, not 1: a
5-image trailing average follows the response of the last 5 s, and a linear decoder of one
averaged image cannot undo that.

### 3.2 Calibration (2D eval scenes): the main negative result
`handoff/explorations/calibration/`. The ROADMAP's open item 2 proposed swapping the
calibration's brightness criterion for a coherence criterion to make E-RECON-013 and
E-RECON-014 pass. Tried on those evals' exact scenes, changing only the pixel score:

- **E-RECON-013** (true skull must score highest against 9 rivals, 3 seeds, 27 comparisons):
  brightness wins 19; coherence factor 18 (4 sub-apertures, the variant fixed in advance) to
  22; amplitude-normalised coherence 21 to 23. None wins all 27. Using every rival's exact
  re-traced travel times instead of the fixed-path shortcut changes almost nothing, so
  E-RECON-011's shortcut is not the cause.
- **E-RECON-014** (calibration must at least halve the travel-time error; ratio after/before):
  brightness 2.18, 2.72, 5.36, 1.15, 5.24; coherence 1.89, 2.87, 2.19, 0.84, 3.32.
- **Started at the true skull**, calibration leaves it in 5 of 5 scenes with both criteria,
  by 86 to 441 ns, while the criterion rises. The true skull is not a stationary point.
- In every unconstrained run the constant `c_water` ends at the top of its prior range
  (1540 m/s) whatever its true value.
- With the three HU-map constants held at their true values, coherence calibrates the lateral
  modes in 2 of 5 scenes (79 to 52 ns, 83 to 50 ns) and fails in 3; brightness fails in 5.
- The residual error that actually blurs (after removing piston, tilt and defocus per field
  point) improves in only 2 of 5 scenes under free coherence calibration. So "the criterion
  is merely blind to shifts of the focus" is at best part of the story.

**Scope:** these are the small eval scenes (48 elements, 21 mm medium, true sensitivity varying
by one to two decades). On the 8 demo scenes the existing brightness calibration reduced the
error in 8 of 8 (197 to 115 ns, D-023). Neither coherence nor a start at the truth has been
tried there. **Why** the criterion rises away from the truth is not known.

### 3.3 Delays-only CT model (reduced run, paired)
On a toy subject, dropping the CT model's amplitudes did **not** bring the predicted operator
closer to the true one (relative error 0.963 with the full model, 0.969 with delays only, for
the uncorrected series; row correlation 0.40 against 0.33). This goes against prediction (1)
of D-037. The full-size run decides.

### 3.4 Frequency
`handoff/explorations/frequency_2d/`, three 2D demo scenes, 2 MHz against 1 MHz at the same
aperture:
- CT timing error is the same in ns and halves in periods (0.38, 0.59, 0.29 to 0.19, 0.30,
  0.14), still two to four times the lambda/14 budget.
- Image correlation with CT timings only: mean 0.52 at 2 MHz, 0.51 at 1 MHz. The worst scene
  gains, the other two lose to the wider resolution cell.
- The skull costs 11 to 12 dB less signal at 1 MHz.
- **A modelling gap found on the way:** the simulator sets its noise against the blood echo
  *at the operating frequency* (`fus.noise`), so it gives 1 MHz the same blood echo as 2 MHz.
  Blood backscatter rises as the fourth power of frequency (measured at 5 to 15 MHz by Shung,
  Sigelmann and Reid, "Scattering of Ultrasound by Blood"; year and pages to verify), so
  1 MHz should have about 12 dB less. That cancels the skull-loss gain. Until the model has
  it, score 1 MHz runs with `configs/lab_averaged_minus12db.yaml`.
- No sign on these scenes that 1 MHz helps. The calibrated-CT regime (residual 71 to 115 ns,
  where 1 MHz would reach the budget) was not tested.

### 3.5 Filtered decoder (reduced runs)
`handoff/explorations/decoder/`. Without noise it scores 1.000 where the averaged decoder is
capped at 0.876. With noise, on three toy runs, the two are equal within scatter (0.54 / 0.70
/ 0.65 / 0.79 against 0.55 / 0.72 / 0.66 / 0.80). There, noise limits decoding and the cap
does not bind. It is reported beside the averaged decoder so the full-size runs decide.
Decoders on lagged principal components were clearly worse (too many coefficients for 96
training images).

---

## 4. What I would do next, in order

### 4.1 Check the decoding scores with block-wise cross-validation (no cluster needed)
**Why first:** averaging is the project's one clear positive result, and its score may be
optimistic. `recon.volume_metrics.run_folds` deals images to 5 folds at random. Images one
second apart share the slow response, and both the averaged and the filtered decoder build a
test image's input from images that are in the training folds. Nothing leaks a *label*, but
the folds are far from independent.

**How:**
1. Add a fold scheme that keeps time together. The task has 3 blocks (onsets 10, 50, 90 s,
   20 s long) in 120 s, so 3 folds of 40 s each, [0, 40), [40, 80), [80, 120): each holds one
   block and its rest. Leave one fold out.
2. Purge: drop from *training* the `n_taps - 1` images on each side of a test fold, so no
   training input overlaps a test input.
3. Report `response_r2` and `response_r2_filtered` under both schemes for: the noise-free
   control (must stay 1.000 single-image), as run, and the averaged preset.
4. Unit-test it on the synthetic bundle of `tests/unit/recon/test_volume_metrics.py`.

**What the result means:** if the averaged score holds under block folds, quote it. If it
drops a lot, the headline is the block-fold number and the random-fold one was flattering.
This changes headline numbers, so it needs a D-xxx entry and the team's decision on which
scheme is primary. Note that 3 folds train on 80 images, not 96; some drop is expected for
that alone, so also run 3 random folds as the like-for-like comparison.

### 4.2 Calibration: find out why, then decide whether to keep it (no cluster needed)
The question that decides the write-up: is "estimate the skull from the ultrasound data"
fixable, or a dead end for this project?

1. **Uniform-scene test.** Build a scene with uniform blood and a skull whose transmission is
   uniform across the aperture, so only focus quality can change a pixel's score. If the true
   skull is the optimum there and not in the eval scenes, uneven sensitivity is what the
   criterion follows. `recon.family_scene.bent_ray_case` builds the eval scenes; the scene's
   CBV and the family member are what to flatten.
2. **Repeat on demo scenes.** `python scripts/run_pipeline.py --config configs/run_demo.yaml
   --seed <s> --out <file>.h5` makes one in 2 to 4 minutes. Run the existing calibration with
   (a) brightness, (b) coherence, (c) `c_water` frozen at its nominal value, and compare
   travel-time error and image correlation. One calibration at demo size is minutes with
   brightness and several times that with 8 sub-apertures.
3. **Candidate remedies, none tried:** freeze or tightly bound the three HU-map constants,
   `c_water` first, since it runs to its bound every time. With the lateral modes at truth,
   leaving the constants at their nominal values costs 17 to 65 ns in the eval's metric but
   only 1 to 7 ns once piston, tilt and defocus are removed, so little of it blurs;
   score each pixel on the blood its own geometry maps to it; estimate element-to-element
   delays from cross-correlation of neighbouring channels, the classical aberration method,
   instead of from an image criterion.
4. **Decision rule I would use:** port calibration to 3D only if, on the demo scenes, some
   variant reduces the travel-time error in most scenes **and** does not walk away when
   started at its own optimum. Otherwise write the calibration up as the limit of the
   approach, with section 3.2 as the evidence. Do not build the 3D version on the
   "use coherence instead" premise: it is refuted.

To make any of this permanent, the coherence criterion has to go into `recon.focus` properly
(a `FocusConfig` option, with its own unit tests); today it only exists in the scratch scripts.

### 4.3 After the cluster results: the reconstruction milestone
The open milestone item "CT-guided reconstruction on all 8 subjects (D-033, D-034)" still
stands. It needs: operators for seeds 1 to 7 (`recon3d_control.slurm` with `--array=0-7`),
the 3D prior's training set and checkpoint regenerated (`scripts/adroit/prior3d.slurm`, a GPU
job with a one-hour limit; the old outputs are gone), then `scripts/recon3d_dps.py`. Leaving the
noise-free control for noisy data is the step after that and has not been designed.

### 4.4 Put the frequency dependence of blood scattering into the simulator
Today it is corrected at scoring time (D-038). The proper fix is in the model: scatterer
amplitude rising as frequency squared (power as the fourth), which also reweights the band
within a pulse. It needs an eval (echo power ratio between two frequencies against 16) and a
decision, because it changes every run that is not at the reference frequency.

### 4.5 Literature checks (no compute)
The ROADMAP says the Phase 0 literature review was written by sub-agents from memory. Verify
before anything is cited in a write-up, at least:
- the noise level (D-017): tie `electronic_snr_db` to a published through-skull sensitivity;
- blood speeds and the speckle decorrelation they imply (the "1.2 to 2.1 looks" rests on them);
- the response amplitude and haemodynamic delay;
- the CT-to-sound-speed variance range attributed to Webb et al. 2018;
- the two absorption laws attributed to Aubry (2003, and the 2022 benchmark values), since
  the 20 dB operator level error is their difference;
- the Shung, Sigelmann and Reid reference of section 3.4 (year, pages, and that the fourth
  power is used here below its measured range).

Every value marked `assumed, to verify` in a config field is on this list too (ROADMAP open
item 10).

### 4.6 Write-up
Supportable now: the simulator and its validation; the 2D table; the operator-mismatch
diagnosis; speckle as the limit; section 3.2 as a negative result. A defensible framing:
"a test bed, and a diagnosis of where CT-guided through-skull reconstruction breaks".
Not supportable: that CT plus a diffusion prior recovers the signal.

### 4.7 Housekeeping
- `README.md`'s status section describes 17 Nov and a `build-out` branch. Update it.
- `results/README.md` links `results/figures/preview_3d_point_targets.png`, which is not in
  the repository.
- `evals/REGISTRY.md` mixes results from two machines. Run the whole suite on one and rebuild it.
- The failing unit test of section 1: make its comparison tolerant, or find why Linux differs.
- Four 3D evals fail awaiting decisions (E-FUS-027, 033, 034, 036), and D-011, D-014, D-017,
  D-023 await confirmation, as does the CT prior's absorption law. With the delays-only CT
  model that law no longer enters the CT model at all, which is one reason to prefer it if
  the full-size test does not argue against it.

---

## 5. Things that will bite

- **Compute.** `configs/sim3d_demo.yaml` peaks near 9 GB and wants many cores. It does not
  fit a 2-core, 7 GB sandbox. The reduced configs in `handoff/explorations/reduced_runs/`
  run in about 5 to 10 minutes on 2 cores and exercise every script; their numbers mean nothing.
- **Seeds and pairing.** Same config and seed give the same subject. `ct_delays` and `1mhz`
  are paired with `demo`; `fine_ct` is not.
- **Lab draws are seeded** from each run's stream `("noise_lab", 0)`, so a table is
  reproducible from the runs, the preset and the code version. One draw per run: differences
  of a few hundredths between tables are within the noise of a draw.
- **`skull_ct` in 2D datasets** is beamformed with the CT model's amplitudes and is nearly
  useless (correlation about 0). The 0.44 of the 2D table is CT *timings only*, re-beamformed
  in `recon`. Do not read a 2D run's stored `skull_ct` series as "the CT correction".
- **Units of the calibration criteria differ.** Margins in log brightness, log coherence and
  normalised coherence cannot be compared with each other; only counts of wins can.
- **Provenance.** Outputs store the git commit, with `-dirty` if the tree had changes. Commit
  before running anything you intend to quote.
- **Thresholds.** Per `CLAUDE.md`, never loosen an eval's threshold to make it pass. The 13
  failing evals stay failing until the physics or the claim changes, with the reason logged.

---

## 6. Vocabulary

| Term | Meaning |
|---|---|
| `skull_das` | Through the skull, beamformed as if there were none ("uncorrected"). |
| `skull_ct` | Through the skull, beamformed with the CT-derived skull model ("CT-corrected"). |
| `skull_true` | Through the skull, beamformed with the true skull ("ideal correction"). |
| `clean_das` | No skull (the reference). |
| `truth` | The ground-truth blood volume. |
| `response_r2` | Cross-validated R^2 of predicting the true task response a(t) from one image (PCA to 10 components, then least squares). The primary score (D-030). |
| `response_r2_filtered` | The same from the last 5 images kept apart (D-038). |
| `reconstruction_r2` | Share of the true change-from-rest pattern one image explains. |
| `map_correlation` etc. | Scores of the mean task image minus the mean rest image against the truth's. |
| Lab, lab preset | Re-drawing a saved run under other measurement settings (`data.noise_lab`, D-031). |
| Control | The same with measurement noise off (D-032). |
| Travel-time error | Amplitude-weighted rms difference of element-to-point delays between a skull model and the true skull; 500 ns is one period at 2 MHz, and about 36 ns (lambda/14) is the usual tolerance. |

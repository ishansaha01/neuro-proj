# Plan: a better skull sound-speed map for CT-guided reconstruction

Status: proposed, 3 Dec 2026. Follows ROADMAP D-033 and D-034 and the diagnosis in the change-log entry "Metric panel and diffusion by projection". Each step ends with a go/no-go gate, and the next step only starts if the gate passes.

**Update, 3 Dec 2026: step 1 is done and its gate says stop CT-only work** (PSF correlation 0.47, below 0.6). Steps 2 to 4 are skipped; the next step is step 5. A first look at step 2, started before the step-1 result came in, agrees. Results in section 7. **Step 5 so far:** the operator needs `hidden_c` to about 1 mm, and the noisy ultrasound data rank skull maps correctly along a path to the truth, so a refinement guided by the data is worth building (section 7). Rays frozen at the CT-visible skull are not accurate enough (delay error 105 ns RMS, limit 36 ns), so the refinement has to update its rays as it goes; random prior draws of `hidden_c` do not help.

## 1. Where we are

The CT can improve the ultrasound images in two ways. One already works. The other fails, and the diagnosis below shows why.

**CT-corrected beamforming works.** In the 8-subject decoding control (Adroit array 3504292):

| Image series | Decoding score (mean ± SD) |
|---|---|
| Uncorrected DAS (`skull_das`) | 0.279 ± 0.103 |
| CT-corrected beamforming (`skull_ct`) | 0.632 ± 0.110 |
| Beamformed with the true skull (`skull_true`) | 0.834 ± 0.049 |
| No skull (`clean_das`) | 0.980 ± 0.006 |

The CT closes more than half of the gap to knowing the skull exactly.

**Model-based reconstruction with the CT-predicted operator fails.** Subject 0, R² of the reconstructed blood volume (uncorrected / CT-corrected data):

| Method | R² |
|---|---|
| Diffusion prior, true operator (oracle) | 0.994 / 0.888 |
| Diffusion prior, CT-predicted operator, one gain from the data | 0.026 / 0.044 |
| Gaussian MAP, CT-predicted operator, one gain from the data | 0.155 / 0.421 |

The method works when the operator is right, so the CT-predicted operator is the bottleneck.

## 2. What the diagnosis found

The CT-predicted operator for `skull_das` (homogeneous beamformer) was rebuilt from the CT-derived medium with its maps swapped for the true ones, one or two at a time. Each rebuild was compared with the true operator `op_skull_das`:
- **Gain:** the least-squares factor from the predicted to the true operator, in dB.
- **Shape error:** the relative error left after that one gain.
- **PSF correlation:** the mean correlation of matching operator rows, i.e. of the point-spread functions.

Subject 0 (seed 0), `configs/sim3d_demo.yaml`. Scratch scripts, run on the Mac and on Adroit (job 3504887):

| Rebuilt with | Gain (dB) | Shape error | PSF corr |
|---|---|---|---|
| CT maps, CT prior's absorption law (Aubry 2003): the exported operator | +19.8 | 0.957 | 0.40 |
| CT maps, true skull's absorption law | −5.7 | 0.958 | 0.42 |
| CT maps, true absorption map | −13.9 | 0.956 | 0.39 |
| True density only (CT speed, truth-law absorption) | −4.7 | 0.957 | 0.43 |
| True density and absorption (only the CT speed left) | −12.9 | 0.955 | 0.40 |
| **True sound speed only** (CT density, truth-law absorption) | +5.1 | 0.214 | **0.98** |
| True speed and density (truth-law absorption) | +7.3 | 0.272 | 0.96 |
| **True speed and absorption (only the CT density left)** | −2.4 | 0.094 | **0.99** |
| True medium (check of the rebuild) | 0.0 | 0.000 | 1.00 |

Conclusions:
1. **The sound-speed map is the cause of the shape error.** Swapping in the true speed alone takes the PSF correlation from 0.42 to 0.98. Swapping density or absorption alone leaves it at about 0.4.
2. **Absorption sets the overall level, which one gain from the data can fix.** The 20 dB gap of the exported operator is the CT prior's choice of absorption law (D-034). E-DATA-014 passes with the truth's law, partly through cancellation.
3. **Density hardly matters.** The CT's bone density is about 9 % too high (2100 vs 1920 kg/m³ at zero porosity), but with true speed and absorption the PSF correlation is 0.99.
4. **Why beamforming tolerates the CT's speed errors and the operator does not.** Beamforming needs the *mean* delay through the skull right. The CT gets it roughly right because its errors partly cancel: bone too thick (13 vs 11 voxels through the probe centre, 19 % more voxels above 1700 m/s) and too slow (2333 vs 2474 m/s mean in true bone). The operator needs the *pattern of residual delays across the aperture*, to a fraction of a wavelength, and that is what the CT gets wrong.

How the CT's speed map differs from the truth, inside the true bone:
- **Too slow:** mean speed 2333 m/s against 2474 m/s.
- **Too thick:** 13 voxels through the probe centre against 11, and 19 % more voxels above 1700 m/s.
- **Overall:** RMS error 168 m/s over the medium box.
- **Where the error comes from:**
  - **Blur:** the CT is reconstructed at 1 mm (the head grid), against the 0.5 mm acoustic grid, on a skull about 5.5 mm thick. The point-spread function of the CT reconstruction blurs it further.
  - **`hidden_c`:** the sound speed X-rays cannot see. It is a random field with a 3 mm correlation length, set so that porosity explains only half the skull's speed variance (`porosity_r2 = 0.5`, from Webb et al. 2018, D-002); its RMS in the skull is 260 m/s. No method that uses only the CT can recover it.

**The open question that decides the plan.** "True sound speed" above includes `hidden_c`. We do not yet know how much of the 0.42 → 0.98 gap is the part of the speed map the CT can see (blur, edges, calibration) and how much is `hidden_c`. Step 1 measures this first.

## 3. The plan

### Step 1: the ceiling of any CT-only speed map (about 1 hour, Mac or Adroit)

**What:** rebuild the operator with the CT-visible part of the true speed map: the true porosity-driven speed (`skull_sound_speed_from_porosity` on the true porosity, true soft-tissue speeds) with `hidden_c` left out. Use the true density and absorption, so speed is the only thing that differs. This is the best any CT-only map can do, learned or hand-written.

**Why:** a learned CT-to-speed model can at best recover this map. If it does not fix the operator, no CT-only method will.

**Gate:**
- PSF correlation ≥ 0.9 (most of the gap is CT-visible): go to step 2.
- PSF correlation ≤ 0.6 (most of the gap is `hidden_c`): skip steps 2 to 4. The speed map must be estimated from the ultrasound data (step 5), and CT-only work stops here.
- In between: do steps 2 and 5 side by side.

Both thresholds are set here, before the run.

### Step 2: a simple corrected CT map (half a day)

**What:** two hand-written fixes to `ct.acoustics.hu_to_acoustic` and its input:
- **(a) Sharpen the CT before mapping it:** Wiener deconvolution with the CT's known point-spread function, or a CT reconstructed at 0.5 mm.
- **(b) Recalibrate:** HU_bone and c_bone fitted to the speed distribution of the step-1 map on training heads (not subject 0).

**Why:** it is the bar a learned model must beat, and it may be enough.

**Measure:** on held-out heads, compared with the formula's speed map: RMS speed error in bone, mean bone speed, bone thickness through the probe centre. Then one operator rebuild on subject 0 and its PSF correlation.

**Gate:**
- PSF correlation within 0.05 of the step-1 ceiling: stop and use this map. A learned model is not needed.
- Otherwise: go to step 3.

### Step 3: a learned CT-to-speed map, plain regression first (1 to 2 days, mostly unattended on Adroit)

**What:**
- **Data:**
  - About 50 new heads from seeds other than 0. Subject 0 is held out, as are 5 validation heads.
  - One whole-head CT per head (one Adroit array task per head).
  - About 10 probe positions per head, each a pair (CT HU, step-1 target speed) on the 57 × 57 × 62 acoustic grid at 0.5 mm, so about 500 pairs.
  - Time one CT scan first and confirm the scale before submitting.
- **Target:** the CT-visible speed map from step 1, not the true speed. `hidden_c` is noise the model cannot learn, and training on it only teaches the model to average it.
- **Model:**
  - The 3D U-Net of `recon/unet.py`.
  - The output is a correction added to the step-2 map, so the model starts no worse than the baseline.
  - The loss is weighted towards bone voxels.

**Measure:** the step-2 metrics, then the PSF correlation of the operator rebuilt for subject 0.

**Gate:**
- It beats step 2 on PSF correlation by more than 0.05: use it, and go to step 4.
- Otherwise: keep the step-2 map.

### Step 4: back to reconstruction (half a day)

**What:**
- Re-export `pred_skull_das` and `pred_skull_ct` with the best speed map from steps 2 and 3.
- Rerun `scripts/recon3d_control.py` and `scripts/recon3d_dps.py` on subject 0, then on more subjects.

**Why:** a better operator only matters if the reconstruction improves.

**Success:**
- CT-guided diffusion R² well above the current 0.03 / 0.04.
- No column of the metric panel clearly worse (the D-034 rule).

### Step 5: estimating what the CT cannot see, from the ultrasound data (only if step 1 says so)

**What:** fit a few parameters of the speed map by how well the predicted operator explains the measured images. Start from the CT's geometry, with global HU_bone and c_bone, then a coarse `hidden_c` field. Use an Adroit array grid, one operator rebuild (5 to 12 min) per grid point.

**Why:** `hidden_c` is invisible to the CT by design (D-002) and, by Webb et al. 2018, in real skulls. Only the ultrasound data carry it.

**Later:** a conditional diffusion model of the speed map given the CT. It would give samples of `hidden_c`, an ensemble of operators, and a posterior over the operator. This is worth it only once steps 3 and 5 show what can be learned from each source.

### Also worth checking (quick, independent of the steps above)

- **The `skull_ct` series:** the same comparison of predicted against true operator, which these runs did not do. The CT-corrected beamformer leaves a smaller residual blur, so its operator may be less sensitive to the speed error.
- **CT-corrected images as the input of reconstruction:** they already carry most of the CT's benefit (decoding 0.63). The operator then only has to model what is left.

## 4. Evals to add (registry entries before the runs; thresholds fixed here)

| ID (proposed) | Claim | Metric | Threshold |
|---|---|---|---|
| E-DATA-015 | The corrected or learned CT speed map matches the CT-visible true speed on held-out heads | RMS speed error over the medium box [m/s] | < 84 m/s, half the formula's 168 m/s on subject 0 (same box, against the true speed) |
| E-DATA-016 | The operator predicted through the corrected or learned map has the true operator's point-spread functions | Mean row correlation with `op_skull_das`, subject 0 | ≥ 0.9 |

The step-1 run is a diagnostic, not an eval. It measures a ceiling and claims nothing about our code.

## 5. Decisions for the user

1. **Accept the step-1 gate** and its thresholds (0.9 / 0.6) as written.
2. **A learned speed map in place of the published formula** is a scientific choice. If steps 3 and 4 pass, it gets its own D-xxx entry that supersedes the CT prior's map, with the published map kept as the documented baseline.
3. **Whether `porosity_r2 = 0.5` stays.** It sets how much of the skull's speed the CT can see, and so the ceiling of step 1. It is grounded in Webb et al. 2018 (23–53 % explained by CT), so the plan keeps it.

## 6. Caveats

- **Sim-trained only:** a model trained on simulated heads learns our material model (D-002). It is evidence that the approach can work, not a map for real CTs. Validating against measured skulls (for example the Aubry 2022 benchmark) is a separate step.
- **Mostly one subject:** the diagnosis is on one subject (seed 0) without measurement noise. Steps 2 to 4 measure on held-out heads and then on more subjects before any claim.

## 7. Results

### Step 1: the ceiling of a CT-only speed map (done, 3 Dec 2026)

`scripts/speed_ceiling3d.py`, subject 0 (seed 0), `configs/sim3d_demo.yaml`, commit 7d4dc64, Adroit array job 3504906 (5 min per case, 16 cores). Each case rebuilds the `skull_das` operator and compares it with `op_skull_das` by `recon.metrics.operator_agreement` (every row; the section-2 table averaged every 7th row).

| Rebuilt with | Gain (dB) | Shape error | PSF corr |
|---|---|---|---|
| Exported CT-predicted operator (baseline, no rebuild) | +19.8 | 0.957 | 0.404 |
| **CT-visible speed** (true speed minus `hidden_c`), true density and absorption | −4.7 | 0.952 | **0.468** |
| True medium (check of the rebuild) | 0.0 | 0.0001 | 1.000 |

**Gate: 0.47 ≤ 0.6, so most of the gap is `hidden_c`.** Even a perfect CT-only speed map leaves the operator almost as wrong as the CT's own map: 0.47 against 0.40 to 0.43. Steps 2 to 4 are skipped, and CT-only work stops here, as section 3 fixed before the run.

Speed maps on the medium box, subject 0 [m/s]:

| | RMS over the box | RMS in the true skull | Mean in the true skull |
|---|---|---|---|
| CT map against the true speed | 168 | 344 | 2330 (true 2465) |
| CT map against the CT-visible speed | 142 | 276 | 2330 (visible 2539) |
| CT-visible against the true speed (`hidden_c`) | 112 | 260 | |

The CT-visible speed is faster than the true speed in this patch of skull (2539 against 2465 m/s). `hidden_c` is zero-mean over the whole skull (`head.microstructure.hidden_sound_speed`), but with a 3 mm correlation length its mean over the few square centimetres under the probe is not: here it is −74 m/s. Part of what the CT cannot see is therefore a local mean offset, not only texture.

### Why: delays through the skull, CT-visible and hidden parts

A proxy for the delay pattern the operator needs: one-way travel time down each straight depth column of the medium box (57 × 57 columns, 0.5 mm), compared between maps. The standard deviation over columns is the pattern; the mean is a shift common to all columns. At 2 MHz the period is 500 ns. Held-out subjects (seeds 0, 5, 6, 7; the CTs of seeds 5 to 7 come from the decoding-control runs, see the caveat below):

| Seed | CT against true | CT against CT-visible | CT-visible against true (`hidden_c`) |
|---|---|---|---|
| 0 | 242 ns | 89 ns | 237 ns |
| 5 | 285 ns | 91 ns | 263 ns |
| 6 | 245 ns | 102 ns | 240 ns |
| 7 | 260 ns | 99 ns | 235 ns |

`hidden_c` alone puts about half a period of RMS delay error across the aperture, and the CT's own errors about a fifth. The two add roughly in quadrature, so fixing the CT-visible part entirely barely changes the total. That is what the step-1 rebuild measured.

### Step 2, first look (exploratory; stopped by the step-1 gate)

Started before the step-1 result came in; scratch scripts, no operator rebuild. Maps fitted on seeds 1 to 4 (least-squares speed error against the CT-visible speed on the medium box), scored on seeds 0, 5, 6, 7 against the CT-visible speed:

| Map | RMS box | RMS skull | Mean skull (visible 2516) | Bone voxels down the centre column (visible 13.8) | Delay mean | Delay pattern |
|---|---|---|---|---|---|---|
| Formula (Aubry 2003, nominal), trilinear | 148 | 270 | 2314 | 16.0 | +131 ns | 95 ns |
| (b) refit HU_bone = 1320, c_bone = 2805 | 127 | 190 | 2470 | 16.0 | −165 ns | 101 ns |
| (b) refit, tricubic interpolation of the CT | 119 | 175 | 2473 | 15.8 | −104 ns | 114 ns |
| (a)+(b) Wiener-sharpened CT (λ = 0.1), refit | 121 | 178 | 2468 | 15.8 | −138 ns | 116 ns |
| Threshold at 425 HU, linear above, one soft-tissue speed below, tricubic | 118 | 183 | 2474 | 15.0 | −42 ns | 106 ns |

- **Recalibration fixes the mean, not the pattern.** It removes the CT's slow bias (2314 → 2470 m/s) and a fifth of the RMS error, but the delay pattern stays at 95 to 115 ns, and the sharper inputs make it worse.
- **Sharpening has little to work with.** Fitting a Gaussian blur from the noise-free CT (the head's material fractions at the scanner's effective HU, `ct.calibration.effective_hu`) to the simulated CT of seed 1 gives σ = 0.56 voxel in-plane and 0.42 voxel along z, on the 1 mm grid. The CT itself is fairly sharp; deconvolving it mostly amplifies noise.
- **The bone is too thick mostly because of the 1 mm grid.** The head's material fractions, which the CT scans, come from the labels at the 1 mm voxel centres (`head.materials.material_fractions`), so the CT sees a staircase skull with no partial volume. The true acoustic medium takes its labels from the signed distance interpolated at 0.5 mm, so its edges are sharp and placed to within the finer grid. A real CT records partial volume, which carries some sub-voxel edge position; this simulated CT cannot. It is a limitation of the CT model (D-028), worth a decision if CT-only work restarts.

### Caveats of these results

- One subject for the operator (seed 0), without measurement noise. The delay proxy covers four held-out subjects and agrees.
- The CTs of seeds 1 to 7 come from the decoding-control runs (Adroit array 3504292, commit 4f9b6b9 with local changes). Their head and CT settings equal the demo config's, but seed 0 rescanned by today's code differs from that run's scan by 4.5 HU RMS, below the 23 HU photon noise in water. Seed 0 here uses the scan the exported operators were built from.
- The ceiling depends on `porosity_r2 = 0.5` (decision 3 of section 5): a larger share of skull speed visible to X-rays would raise it.

### Step 5, experiment 1: how fine must a `hidden_c` estimate be? (3 Dec 2026)

The `skull_das` operator rebuilt through the CT-visible speed plus a smoothed copy of the true `hidden_c` (Gaussian inside the skull, normalised convolution), subject 0; scratch script `outputs/diag/hidden_blur/hidden_blur.py` on Adroit, array job 3504934:

| `hidden_c` given to the operator | PSF corr | Shape error | Gain (dB) | RMS of `hidden_c` left [m/s] |
|---|---|---|---|---|
| none (CT-visible, step 1) | 0.468 | 0.952 | −4.7 | 260 |
| its mean over the skull only | 0.458 | 0.957 | −6.7 | 249 |
| smoothed, σ = 5 mm | 0.553 | 0.913 | −5.9 | 182 |
| smoothed, σ = 3 mm | 0.664 | 0.806 | −4.0 | 142 |
| smoothed, σ = 2 mm | 0.790 | 0.620 | −2.4 | 106 |
| smoothed, σ = 1 mm | 0.958 | 0.243 | −0.7 | 50 |
| smoothed, σ = 0.5 mm | 0.994 | 0.080 | −0.2 | 23 |

The σ = 1, 2 and 3 mm rows are reproduced exactly by `scripts/hidden_path3d.py` (experiment 2), which is the committed version of this rebuild.

- **The mean offset is not the problem.** Restoring the −74 m/s skull mean changes nothing.
- **The operator needs `hidden_c` to about 1 mm**, finer than its 3 mm correlation length. A fit of a few global parameters (the plan's first idea for step 5) cannot work; what has to be estimated is a field with hundreds of degrees of freedom under the probe.

### Step 5, experiment 2: can the data guide a refinement? (criterion fixed before the run, 3 Dec 2026)

Operators along a path from the CT-visible skull to the true one (`scripts/hidden_path3d.py`): `alpha_a` (a × the true `hidden_c`, a = 0, 0.25, 0.5, 0.75, 0.9, 1, 1.1, 1.25) and `sigma_s` (`hidden_c` smoothed by s = 1, 2, 3 mm). Each is scored by the evidence of the subject's images under it (`scripts/score_operators3d.py`), on the noise-free and on the noisy images; all scores from one run on one machine.

**The data can guide a local refinement** if, on the **noisy** images:
1. the evidence rises monotonically along a = 0, 0.25, 0.5, 0.75, 0.9, 1;
2. a = 1 beats a = 1.1 and a = 1.25 (the evidence peaks at the truth, not beyond it);
3. it orders the smoothed maps as the operator does: 1 mm > 2 mm > 3 mm > CT-visible.

If 1 fails between a = 0.5 and 1 on the noisy images, the noise hides the fine structure the operator needs (the blur experiment: about 1 mm), and refinement from these data is not worth building.

**Result (3 Dec 2026): all three conditions hold. The data can guide a local refinement.** Subject 0; operators from Adroit array 3505007 (commit d858b32), scored on the Mac in one run (`outputs/hidden_path/seed0/scores.json`). Log evidence per image, maximised over the noise level:

| Operator | PSF corr | Noise-free | Noisy | MAP R², noise-free | MAP R², noisy |
|---|---|---|---|---|---|
| CT formula (exported) | 0.404 | 4116 | 392 | 0.595 | 0.028 |
| a = 0 (CT-visible) | 0.468 | 5136 | 592 | 0.415 | 0.011 |
| a = 0.25 | 0.564 | 6233 | 738 | 0.432 | 0.010 |
| a = 0.5 | 0.697 | 8440 | 939 | 0.464 | 0.009 |
| a = 0.75 | 0.879 | 11415 | 1170 | 0.633 | 0.009 |
| a = 0.9 | 0.975 | 13958 | 1297 | 0.831 | 0.008 |
| **a = 1 (true)** | 1.000 | 25000 | **1351** | 1.000 | 0.007 |
| a = 1.1 | 0.976 | 13100 | 1343 | 0.850 | 0.007 |
| a = 1.25 | 0.883 | 9003 | 1220 | 0.696 | 0.006 |
| σ = 1 mm | 0.958 | 12306 | 1261 | 0.701 | 0.008 |
| σ = 2 mm | 0.790 | 8423 | 940 | 0.506 | 0.009 |
| σ = 3 mm | 0.664 | 6346 | 716 | 0.457 | 0.009 |

1. Monotone along a = 0 to 1 on the noisy images: 592, 738, 939, 1170, 1297, 1351. **Holds.**
2. a = 1 beats a = 1.1 (by 7 per image, 870 over the 120 images) and a = 1.25. **Holds.**
3. 1 mm > 2 mm > 3 mm > CT-visible: 1261 > 940 > 716 > 592. **Holds.**

The noisy evidence tracks the PSF correlation closely, and its peak is at the truth. The noise-free evidence is far sharper (the truth explains noise-free data exactly), as expected.

**A first scoring was wrong, and why.** The first run maximised the evidence over the coarse noise grid of `scripts/recon3d_control.py` (17 levels, steps of ×1.78). It gave a non-monotone noisy path (a = 0.75: 1079, a = 0.9: 1076, a = 1: 1023, a = 1.1: 1079), failing conditions 1 and 2. Missing the best noise level by half a step costs about n (Δ ln σ)² ≈ 4913 × 0.29² ≈ 400 per image, more than the differences between operators. The chosen levels jumped accordingly (0.135 to 0.233 between neighbouring operators). The evidence of the criterion is the maximum over the noise level, so the fix is to resolve that maximum: 321 levels over the same range (steps of ×1.029, under 1 per image), `recon.volume_inverse.EVIDENCE_COMPARISON_GRID`. The criterion is unchanged. The coarse-grid scores are kept in `scores_coarse.json`. The coarse grid stays as it was where it sets the reconstruction's noise level (`scripts/recon3d_control.py`), so the control's results do not change.

**Caveats.**
- One subject, one noise draw, and a one-dimensional path through the truth. It shows the evidence has the right slope near the truth along these directions, not that a search from the CT-visible map in hundreds of dimensions finds it.
- The noise model of the evidence is Gaussian with one level for every voxel, while the noisy images carry speckle, whose variance grows with the signal. The model is misspecified, and still ranks the operators right here.
- **With noise, the per-image MAP R² is about 0.01 for every operator, the true one included** (1.00 without noise). A better operator cannot show up in that score; its value has to be measured with scores that pool images (the decoding score of D-030, or reconstructions of the mean task change).

### Next

1. **A fast, differentiable operator.** A rebuild takes 2.4 min on the Mac (bank 69 s, almost all eikonal solving; operator assembly 76 s). Freezing the rays of the CT-visible medium makes travel times linear in the slowness (Fermat's principle: the first-order change of travel time is the slowness change integrated along the unperturbed ray), so a bank costs about 3 s once the CT-visible eikonal fields are stored (about 0.8 GB). Assembly then needs a GPU implementation with automatic differentiation. First check: how well the frozen-ray delays reproduce the true bank's delays (a threshold to be fixed before the check).
2. **Refinement:** maximise the evidence over a `hidden_c` field on a 1 mm grid in the skull, from the CT-visible map, with the gradient of the surrogate; then the same with the learned prior (`recon.speed_prior`) as the prior term.
3. **The oracle prior ensemble** (array 3504943, partly held) is now a lower priority: samples from the prior, weighted by the evidence, are the route the blur experiment makes unlikely. Its finished tasks will be rescored with the fine grid.

### Step 5, experiment 3: do frozen rays give the true skull's bank? (criterion fixed before the run, 3 Dec 2026)

Rays from the CT-visible medium's eikonal fields; along them, the slowness, absorption, interfaces and spreading of the true medium (a = 1, the largest change of the path). Compared with the true medium's own bank and operator, subject 0:
1. **Delays:** RMS error of `delay_residual`, weighted by the true bank's amplitude over every element-node pair, below **36 ns**: T/14 at 2 MHz, the Maréchal λ/14 wavefront budget of E-FUS-005.
2. **Operator:** PSF correlation of the frozen-ray operator with `op_skull_das` at least **0.95**, about the σ = 1 mm level the refinement targets (0.958).

If both hold, frozen rays are a sound surrogate across the whole path. If 1 fails, the rays bend too much between the CT-visible and the true skull, and the surrogate needs its rays updated during the refinement.

**Result (Mac, commit 0b4741a; scratch script, run once): both criteria fail.**

| Bank or operator | Delay RMS vs true bank (amplitude-weighted) | PSF correlation with `op_skull_das` |
|---|---|---|
| CT-visible medium, its own rays | 327 ns | 0.468 |
| Frozen rays: CT-visible rays, true medium along them | **105 ns** (limit 36) | **0.888** (limit 0.95) |
| Frozen delays only, true bank's amplitude and absorption | 105 ns | 0.910 |

- Freezing the rays removes two thirds of the delay error, but not enough. The largest single error is 1.18 µs, more than two periods.
- The error is biased: frozen-ray times exceed the true times by 65 ns on average. Fermat's principle predicts the sign, because the true rays are the fastest paths through the true medium and any other path is slower. The spread around that bias is about 83 ns.
- The delays carry most of the loss: with the true amplitudes and absorption the operator only rises from 0.888 to 0.910. The frozen amplitudes differ by 26 % RMS.
- **Control:** the same construction with the CT-visible medium along the CT-visible rays reproduces the CT-visible bank to float32 rounding (largest delay difference 0.2 ps; amplitude and absorption 3e-8 relative). The failure is the bending of the rays, not the construction.

As the criterion says, the surrogate needs its rays updated during the refinement. This is the usual scheme of travel-time tomography: linearise around the current rays, take a step, trace again. One update costs one eikonal set, 64 s on the Mac. Whether a few updates are enough depends on how far rays move per step, which is the next check.

### Step 5: oracle prior ensemble (Adroit array 3504943, tasks 0 to 12)

`hidden_c` replaced by exact draws from its prior given the true porosity (10 draws, tasks 3 to 12); scored on the noise-free images with the coarse grid, so differences under about 400 per image are not resolved. Every draw is unrelated to the true field (correlation −0.21 to 0.17; RMS error 303 to 399 m/s, against 260 m/s for `hidden_c` itself). Their evidence ranges from 1819 to 4357 per image, all below the CT-visible map alone (5008). Draws from the prior land too far from the truth for the evidence to pick a good one, which agrees with experiment 1: the field is needed at 1 mm, and an unconditional draw gets nothing at that scale right. Tasks 13 to 34 were cancelled. The finished tasks are being rescored on the fine grid (Adroit job 3505331).

**Rays frozen halfway (a = 0.5), the same criteria, committed before the run (9bbadb0):** delays 41.6 ns RMS (limit 36: fails narrowly), operator PSF correlation **0.969** (limit 0.95: passes); 0.979 with the true amplitudes. Mean bias 20 ns, again positive. Halving the change cuts the delay error by 2.5 (105 → 42 ns). A pure second-order error, as Fermat's principle gives for small changes, would cut it by 4. Extrapolating with the measured exponent (1.3), a ray update every third of the way (Δa ≈ 0.33) meets both criteria, so about three ray updates would carry the refinement from the CT-visible skull to the true one. That holds for steps along the true direction; a refinement's steps follow the gradient and may need more.

### Next

1. ~~How far do rays move per step?~~ Done above: about three ray updates.
2. **A differentiable operator** around the current rays, as planned, with ray updates in an outer loop.
3. **Refinement** of a `hidden_c` field on a 1 mm skull grid by maximising the evidence, then with the learned prior.

### Step 5 under D-035: frozen-ray travel times (4 Dec 2026)

Built: travel times along frozen rays and their gradient (`fus.backends.frozen_ray3d`; ROADMAP change log of 4 Dec). Eval E-FUS-037 finds the frozen-ray error is not purely second order: on a tilted slab, 43 to 49 % of the delay change the tracer makes is missed at first order, though the prediction correlates 0.90 with it. That is good enough for gradient steps with ray updates in between. The cause, probably the tracer's own paths not being least-time paths, is left open. Next: the operator in torch with automatic differentiation, checked against `dense_pd_operator`, then the evidence in torch.

### Step 5, experiment 4: estimate `hidden_c` from the data (D-035 first test; criteria fixed before the run, 4 Dec 2026)

`scripts/refine_skull_speed3d.py`, subject 0. Start: the CT-visible medium (idealised CT: true speed minus `hidden_c`, true density, absorption and skull outline). Data: the run's 120 noisy `skull_das` images. Unknown: the hidden speed inside the skull, through the Gaussian prior with the simulator's correlation length and r2 (an oracle on the statistics, not the field). Objective: 120 × log evidence per image − |z|²/2, noise level fitted along. Three ray updates; L-BFGS with at most 30 evaluations between them. Fixed before the run.

**Primary score:** PSF correlation of the final medium's re-traced operator with `op_skull_das`. Reference points: CT-visible 0.468, true `hidden_c` smoothed by 2 mm 0.790, by 1 mm 0.958.
- **Works:** at least 0.79. The data recover structure of `hidden_c` finer than 2 mm, which the CT cannot give.
- **Strong:** at least 0.958, the 1 mm level.
- **Fails:** below 0.6, the step-1 gate: little of the gap closed.
- Between 0.6 and 0.79: partial. The next checks are more evaluations or ray updates, and the identifiability count of D-035.

**Diagnostics, not gates:**
- Correlation of the estimate with the true `hidden_c` in the skull.
- Evidence of the final operator against the true one's. If the final evidence is at least the truth's while the PSF correlation stays low, the data do not determine the field, and the estimate fits the noise instead.
- Change of the frozen operator's PSF correlation over the ray updates.

**Result (Adroit job 3507478, A100 40 GB slice, commit 3853382, 119 min): partial, and the evidence prefers a wrong skull.**

| | Operator PSF correlation (re-traced) | Evidence per image (noisy, fine grid) | `hidden_c` correlation with truth |
|---|---|---|---|
| Start (CT-visible) | 0.468 | 592 | 0 |
| After ray update 1 (frozen) | 0.598 | 1384 | 0.33 |
| After ray update 2 (frozen) | 0.635 | 1486 | 0.46 |
| **Final** (after update 3, re-traced) | **0.602** | **1457** | 0.39 |
| True skull | 1 | 1350 | 1 |

- **Primary score: 0.602, partial** (0.6 to 0.79): just above the failure line, well below "works".
- **The diagnostic fixed beforehand fires.** The final skull's evidence (1457) is above the true skull's (1350), measured with the same function, while its operator stays far from the truth. The estimate's RMS error (294 m/s) is larger than the true field's own RMS (260 m/s), so predicting zero would have been closer. Under this objective, a wrong skull explains the noisy images better than the true one by about 107 per image (13 000 in total), against a prior penalty of about 200 (|z|^2/2 with |z| = 21).
- **More fitting made the skull worse.** From update 2 to update 3 the evidence rose (1486 to 1513, frozen) while the PSF correlation (0.635 to 0.600) and the correlation with the truth (0.46 to 0.39) fell.
- **The frozen rays are not the cause:** the final score is re-traced. Re-tracing cost about 34 per image at the first update, as E-FUS-037 suggests.

Reading: the data do carry information about `hidden_c` (correlation 0.46 at best, against 0 for prior draws). But the objective has a maximum away from the truth, so maximising it harder moves away. Experiment 2 only showed that the evidence peaks at the truth along one path the truth defined. Likely causes, to be told apart next:
1. **Noise.** With 120 noisy images the per-pixel noise is large (fitted sigma about 0.17 in noise-floor units; per-image MAP R^2 is about 0.01 even with the true operator), and thousands of skull parameters can fit part of it.
2. **A misspecified likelihood.** The evidence assumes Gaussian noise of one variance and a Gaussian blood prior with 100 components. The run's noise is speckle, whose variance grows with the signal (`recon.likelihood`). A flexible operator can reshape itself to fit what the Gaussian model gets wrong.

**Next, one run each, criteria fixed before running:**
- The same refinement on the noise-free images (`Subject.problem`). If it reaches the truth, noise is the limit, and the fix is pooling or more images. If it does not, the objective itself is wrong for the skull.
- The Fisher information of the evidence at the true skull, to count how many combinations of `hidden_c` the 120 images determine.

### Step 5, experiment 5: overfitting or a wrong objective? (criteria fixed before the runs, 5 Dec 2026)

Two runs of `scripts/refine_skull_speed3d.py` on subject 0 with experiment 4's settings (3 ray updates, 30 evaluations each), run at the same time on Adroit (`scripts/adroit/refine_speed.slurm`). Estimate per run: about 2 h on an A100, as experiment 4 (119 min), plus about 2 min per held-out scoring.

**Run A, held-out (`--hold-out`):** fit on the 60 even-numbered noisy images (30 per label), score on the 60 odd-numbered ones as well. The held-out evidence of the frozen operator is recorded after each ray update, and of the start, final and true operators at the end (`operator_evidence`, fine noise grid).
- **Overfitting** if the final skull's held-out evidence is below the true skull's. The fit then explains this noise draw and not the skull, and cause 1 of experiment 4 holds.
- **Held-out evidence picks the best update** if the update with the highest held-out evidence also has the highest PSF correlation of the three (within 0.01). Then it is a stopping rule that needs no truth.
- **Not overfitting** if the final skull beats the truth on the held-out images too. A wrong skull then explains any noisy images of this subject better than the true one, which points to the likelihood (cause 2).

**Run B, noise-free (`--images clean`):** fit the 120 noise-free images `A X` (same units as the noisy ones).
- **Noise is the limit** if the true skull's evidence is above the final's and the PSF correlation reaches 0.79 (experiment 4's "works").
- **The search is the limit** if the true skull's evidence is above the final's but the PSF correlation stays below 0.79: the objective is right, and the frozen rays, the evaluation budget or a local maximum stop it.
- **The objective is wrong** if the final's evidence is at least the truth's even without noise: the Gaussian blood prior or the single gain lets a wrong skull explain exact data better.

The PSF correlation of run A is not compared with a threshold: with half the images the fit has less data than experiment 4. If run B fails numerically (the noise variance it fits can shrink until the Cholesky factorisation fails), that is reported as the result.

**Results (Adroit jobs 3508899 and 3508900, commit 440235a, 1.8 h each).**

Run A, held-out (fit on the 60 even-numbered noisy images):

| | PSF correlation | Evidence, fitted images | Evidence, held-out images |
|---|---|---|---|
| Start (CT-visible) | 0.468 | 603 | 581 |
| After ray update 1 (frozen) | 0.592 | 1396 | 1383 |
| After ray update 2 (frozen) | **0.652** | 1482 | 1469 |
| After ray update 3 (frozen) | 0.603 | 1522 | **1509** |
| **Final** (re-traced) | **0.612** | 1428 | **1421** |
| True skull | 1 | 1354 | **1347** |

- **Not overfitting.** The final skull's held-out evidence (1421) is above the true skull's (1347) on images it never saw, by 74 per image; every ray update's was too. A wrong skull explains any noisy images of this subject better than the true one: the likelihood is misspecified (cause 2 of experiment 4).
- **Held-out evidence does not pick the best update.** It rises through update 3 (1509), while the PSF correlation peaks at update 2 (0.652). It is no stopping rule.

Run B, noise-free:

| | PSF correlation | `hidden_c` correlation | RMS error [m/s] | Evidence per image |
|---|---|---|---|---|
| Start | 0.468 | 0 | 260 | 5134 |
| After ray update 1 | **0.711** | 0.63 | 222 | 12 482 |
| After ray update 2 | 0.702 | 0.62 | 277 | 13 028 |
| After ray update 3 | 0.698 | 0.59 | 297 | 13 125 |
| **Final** (re-traced) | **0.692** | 0.59 | 297 | 12 822 |
| True skull | 1 | 1 | 0 | **25 000** |

- **The search is the limit.** The true skull's evidence is far above the final's (25 000 against 12 822), and the PSF correlation stays below 0.79 (0.692). Without noise the objective ranks the truth first, but the fit stops on a lower maximum: after the first update its evidence still rises while its PSF correlation, its correlation with `hidden_c` and its RMS error all get worse (the field's extremes grow, as in experiment 4).
- Noise costs about 0.1 of PSF correlation at the first update (0.711 against 0.592 for run A and 0.598 for experiment 4).

Run B2, noise-free with 5 ray updates of 40 evaluations (Adroit job 3508959, commit 29cf40a, 3.3 h):

| After ray update | PSF correlation | `hidden_c` correlation | RMS error [m/s] | Evidence (frozen) |
|---|---|---|---|---|
| 1 | 0.700 | 0.62 | 235 | 12 679 |
| 2 | 0.679 | 0.57 | 316 | 13 126 |
| 3 | 0.687 | 0.57 | 308 | 13 156 |
| 4 | 0.682 | 0.52 | 332 | 13 409 |
| 5 | 0.686 | 0.52 | 323 | 13 646 |
| **Final** (re-traced) | **0.685** | 0.52 | 323 | 13 464 (true: 25 000) |

- **A local maximum or the frozen rays, not the budget:** B2 does not reach 0.79 (0.685, below run B's 0.692). More evaluations raise the evidence while the field moves away from the truth.

Reading: two separate problems. With noise, the evidence ranks skulls wrongly (experiment 7 tests a likelihood whose noise grows with the signal). Without noise, the search from the CT-visible skull stops on a wrong maximum near 0.70; run B2 (larger budget) and experiment 6 (how many directions the images set) bear on it.

**Run B2, noise-free with a larger budget (added before any result of run B, 5 Dec 2026):** run B with 5 ray updates of 40 evaluations (`RAY_UPDATES=5 EVALUATIONS=40`, about 4 h). If run B ends with the truth's evidence above the final's but below 0.79, B2 tells whether a larger budget closes the gap: **budget is the limit** if B2 reaches 0.79, **a local maximum or the frozen rays** if it does not.

### Step 5, experiment 6: how many combinations of `hidden_c` do the images determine? (reading fixed before the run, 5 Dec 2026)

The Fisher information of the subject's 120 noisy `skull_das` images in the white noise `z` of the Gaussian hidden-speed prior, at the true medium with its rays frozen there and the noise variance at the evidence's best (`scripts/fisher_skull_speed3d.py`, `recon.skull_speed3d.HiddenSpeedFisher`). In `z` the prior is `N(0, I)`, so each eigenvalue above 1 is a combination of the hidden speed that the images set better than the prior. The 100 largest eigenvalues come from 100 Lanczos steps (one product costs about one refinement evaluation: about 2 h on an A100). Counted: Ritz values above 1 whose residual bound is under 1 % of the value, `N1`.

- **`N1` below 10:** the images set only a few global patterns of the field. Fitting `z` freely (experiment 4) cannot work; the field has to come from a prior (the learned speed prior of D-035).
- **`N1` from 10 to 100:** the images set a coarse field. The refinement should fit the leading Fisher directions only, with the prior for the rest.
- **`N1` at 100, the Lanczos budget (a lower bound):** the images carry many combinations; experiment 4's wrong maximum then comes from the objective (read with experiment 5), not from a lack of information.

The leading eigenvectors are saved as hidden-speed maps (`modes.npy`) to see which scales and places the images inform. The Fisher information holds the noise variance fixed and uses the evidence's Gaussian model; if experiment 5 finds the likelihood misspecified, the counts are those of that model.

### Step 5, experiment 7: an evidence whose noise grows with the signal (criterion fixed before the run, 5 Dec 2026)

**Why.** Run A of experiment 5 gave its first held-out score before its end: after one ray update the fitted skull scored 1382.5 per image on the 60 images it never saw, against 1347.2 for the true skull on the same images (`operator_evidence`, fine grid, Mac). So the wrong skull explains unseen images better too: not overfitting to the noise draw, a misspecified likelihood (cause 2 of experiment 4). The run's noise confirms it: noise minus the noise-free image `A X`, per voxel over the 120 images, has variance `0.0056 + 0.60 s^2` in noise-floor units (`s` the voxel's mean noise-free signal; standard deviation 0.07 at the dimmest fifth of voxels, 0.38 at the brightest), skewness 0.54: speckle, whose variance grows with the signal. The evidence assumes one variance for every voxel (about 0.17^2).

**Change.** Per-voxel noise variance `v_p = a + b ybar_p^2`, `ybar_p` the voxel's mean over the images (from the data only, so an operator cannot shape it), `a` and `b` maximised with the evidence as `v` was. The evidence stays Gaussian and exact (Cholesky).

**Criterion, on the run's 120 noisy images, subject 0, every operator scored the same way on the Mac:**
1. the true skull's evidence is above experiment 4's final skull's (the ranking the present evidence gets wrong);
2. it is above experiment 4's start (the CT-visible skull);
3. along experiment 2's path it rises monotonically over a = 0, 0.25, 0.5, 0.75, 0.9, 1 and a = 1 beats a = 1.1 and 1.25.

**Passes** if all three hold: rerun the refinement on the noisy images with it (experiment 4's settings). **If 1 fails**, a Gaussian likelihood with this variance is not enough, and the next step is the speckle likelihood (`recon.likelihood`).

**Result (Adroit job 3509022, A40, commit f012c88, `scripts/rank_noise_models3d.py`): passes.** Log evidence per image of the 120 noisy images:

| Operator | PSF corr | One noise variance | Signal-dependent noise | Fitted `b` |
|---|---|---|---|---|
| a = 0 (CT-visible; experiment 4's start) | 0.468 | 592 | 3299 | 0.730 |
| a = 0.25 | 0.564 | 738 | 3361 | 0.692 |
| a = 0.5 | 0.697 | 939 | 3443 | 0.650 |
| a = 0.75 | 0.879 | 1170 | 3536 | 0.607 |
| a = 0.9 | 0.975 | 1297 | 3571 | 0.589 |
| **a = 1 (true)** | 1 | 1350 | **3576** | 0.585 |
| a = 1.1 | 0.976 | 1343 | 3558 | 0.592 |
| a = 1.25 | 0.883 | 1220 | 3501 | 0.619 |
| **Experiment 4's final** | 0.602 | **1457** | 3468 | 0.627 |

1. The true skull is above experiment 4's final skull: 3576 against 3468 (with one variance the final led by 107). **Holds.**
2. Above the start: 3576 against 3299. **Holds.**
3. Monotone from a = 0 to 1 (3299, 3361, 3443, 3536, 3571, 3576), and a = 1 beats 1.1 (3558) and 1.25 (3501). **Holds.**

The fitted `a` is 0.0050 to 0.0051 for every operator and `b` at the true skull is 0.585, against the run's measured noise `0.0056 + 0.60 s^2`. Wrong operators raise `b` (to 0.73 for the CT-visible skull): the model reads their misfit as extra speckle. The new model fits the images far better than one variance (3576 against 1350 per image for the true skull).

### Step 5, experiment 8: the refinement with signal-dependent noise (criteria fixed before the runs, 5 Dec 2026)

Experiment 7 passed, so the refinement is rerun on the noisy images with `--noise signal` (`a` and `b` fitted along with `z`). Two runs at once on Adroit, each about 2 h:
- **8a:** experiment 4's settings (all 120 noisy images, 3 ray updates of 30 evaluations). Primary score, as experiment 4: PSF correlation of the re-traced final operator. **Works** at 0.79 or more, **partial** from 0.6 to 0.79, **fails** below 0.6. Diagnostic: the true skull's signal-noise evidence at least the final's (the objective's maximum is not elsewhere). Reference: run B, noise-free, stopped at 0.692 on a lower maximum of a correct objective; reaching it would mean the noise is no longer the limit, the search is.
- **8b:** the same with `--hold-out`. **The misspecification is fixed** if the true skull's signal-noise evidence on the 60 held-out images is above the final's (in run A, with one variance, the final led by 74).

The Fisher count of experiment 6 used one noise variance and is to be recomputed with this model if 8a works.

**Result (Adroit jobs 3509341 and 3509342, A40, commit d3b20cb, 1.8 h and 1.9 h): 8a works (0.942); both evidence checks miss narrowly.** A first submission (3509240, 3509241) crashed on a device mismatch, fixed in d3b20cb.

| | Operator PSF correlation | Speckle-noise evidence per image | Fitted `b` | `hidden_c` correlation with truth | RMS error [m/s] |
|---|---|---|---|---|---|
| Start (CT-visible) | 0.468 | 3299 | 0.730 | — (zero field) | 260 |
| After ray update 1 (frozen) | 0.825 | 3544 | | 0.71 | 180 |
| After ray update 2 (frozen) | 0.933 | 3577 | | 0.82 | 143 |
| **8a final** (re-traced) | **0.942** | **3580** | 0.585 | 0.83 | 141 |
| 8b final (re-traced; fitted on 60 images) | 0.942 | 3587 | 0.578 | 0.82 | 142 |
| True skull | 1 | 3576 | 0.585 | 1 | 0 |
| Experiment 4 final (one noise level) | 0.602 | | | 0.39 | 294 |

- **8a works: 0.942**, above the 0.79 mark and just under the 1 mm level of experiment 4's scale (0.958). The same settings with one noise variance reached 0.602. The estimate's RMS error (141 m/s) is about half the field's own RMS (260 m/s); experiment 4's (294) was larger than it.
- **Every update helps.** The operator match rises at each ray update (0.825, 0.933, 0.942) instead of turning back as in experiment 4, and the fitted speckle level `b` falls from 0.73 at the start to 0.585, the value the true skull gives (experiment 7: 0.585; measured on the run: 0.60).
- **8a's diagnostic misses narrowly.** The final's speckle-noise evidence is 4.0 per image above the true skull's (3579.8 against 3575.7; experiment 4's final led by 107 per image under its own evidence). Under the old one-variance evidence the true skull now leads (1350 against 1323).
- **8b: the criterion is not met.** On the 60 held-out images the final leads the truth by 4.1 per image (3583.6 against 3579.5). In run A, with one variance, the final led by 74. The lead is the same on held-out images as on fitted ones (4.1 against 4.4), so it is not overfitting. The held-out evidence rises at every update (3307, 3552, 3581, 3585) with no peak to stop at.

Reading: the one-variance noise model was the main reason experiment 4 failed, and the misfit it caused was worth about 0.34 of operator match. What remains is small. A final 0.06 from the true operator scores about 4 per image better than the truth on held-out data, so a small misspecification is left (the 100-component blood prior, or the Gaussian shape of the speckle: experiment 7 measured a skewness of 0.54). It does not move the estimate far.

Next:
- Reconstructions with 8a's and 8b's operators (Adroit jobs 3509887, Gaussian MAP, and 3509888, diffusion): on experiment 2's path curve, PSF 0.94 lies between σ = 1 mm (0.958, MAP R² 0.70) and a = 0.75 (0.879, 0.63). Done: noise-free MAP R² 0.775 (table at the end of "What a better skull buys in reconstruction").
- Run B3 (below), to check run B's reading.
- The Fisher count with the speckle-noise model, as fixed above, is now due.

**Run B3: run B with the speckle-noise evidence (criterion fixed before the run, 5 Dec 2026).** Run B (noise-free images, one noise variance) stopped at 0.692, and B2 at 0.685; their reading was a local maximum or the frozen rays. 8a passed 0.79 on noisy images with the speckle model, so run B's limit may have been its noise model instead. B3: `--images clean --noise signal`, 3 ray updates of 30 evaluations, otherwise run B. **The noise model was run B's limit** if B3 reaches 0.79. If it stays below 0.79, run B's reading stands for the noise-free images.

**Run B3 result** (Adroit refinement job 3509889, commit cd09ef7; operators scored by job 3510246, `outputs/refine_speed/clean_signal/recon_scores.json`):

| Stage | PSF corr | Correlation with `hidden_c` | RMS error [m/s] |
|---|---|---|---|
| CT-visible start | 0.468 | 0 | 260 |
| Update 0, frozen rays | 0.905 | 0.812 | 147 |
| Update 1, frozen rays | 0.957 | 0.832 | 139 |
| Update 2, frozen rays | 0.961 | 0.836 | 137 |
| **Final, re-traced** | **0.960** | | |

- **The noise model was run B's limit.** B3 reaches 0.960 against the criterion's 0.79, where runs B and B2, with one noise level, stopped at 0.69. Run B's reading (a local maximum, or the frozen rays) is withdrawn.
- **B3 is the best estimate so far by the operator:** 0.960 against 8a's 0.942, and 0.836 against 8a's 0.826 for the correlation with `hidden_c`. It used noise-free images, so it is an upper reference for 8a, not a competitor.
- **Its noise-free MAP R² is 0.750,** a little below 8a's 0.775 although its operator is closer (the table "With experiment 8's estimates" below). PSF correlation and reconstruction quality again disagree at this level.
- **On noise-free images the fitted speckle noise goes to its pure-speckle limit:** the electronic term `a` falls from 0.0056 to 3e-9 noise-floor units, and `b` to 0.0025.
- **The run crashed after the fit, while scoring.**
  - For every operator, the script refits `a` and `b` from `NOISE_STARTS` (`fit_signal_noise`). On noise-free images that refit's line search reaches a noise variance at which the image covariance is not positive definite, and the Cholesky factorisation fails.
  - The run had already saved `op_start.npy` and `op_final.npy`, so job 3510246 scored them with the one-noise-level evidence, which cannot fail this way. Experiment 4 used the same scoring.
  - `hidden.npy` and `result.json` were not written. The correlations in the table come from the log's update lines, which use the medium of each update.
  - The noisy-image runs (8a, 8b, experiment 9) are not affected: their refit stays well away from zero noise.

**Experiment 6b: the Fisher count under the speckle-noise model (reading fixed before the run, 5 Dec 2026).** As fixed above once 8a worked: experiment 6 again, with the noise variance `a + b ybar^2` at its best for the true operator (`--noise signal`). 200 Lanczos steps instead of 100, because experiment 6's count was still rising at its budget (about 4 h on an A40). Read as in experiment 6, by `N1`, the converged Ritz values above 1:
- At step 100, compared with experiment 6's 77 at the same budget: does the speckle model give the images more information about `hidden_c`, or less?
- At step 200: below 10, 10 to 100, or 100 and more (a lower bound if it reaches 200).
The count is descriptive now: 8a already works with all of `z` free. It tells whether fitting only the leading directions could make the fit cheaper or steadier, and how far past the prior the images reach.

**Experiment 6b result** (Adroit job 3510086, commit 1aa583b, 76 min on an A100; `outputs/fisher_speed/signal/`). The noise at its best for the true operator is `a` = 0.0050 and `b` = 0.585 (noise-floor units), with log evidence 3575.7 per image.

| Lanczos steps | `N1` (converged, above 1) | Above 10 | Above 100 | Largest eigenvalue |
|---|---|---|---|---|
| 100 (experiment 6, one noise level) | 77 | 77 | 50 | 49 513 |
| 100 (6b, speckle model) | 74 | 74 | 54 | 31 811 |
| 200 (6b) | **141** | 94 | 54 | 31 811 |

- **At step 100 the count is about the same: 74 against 77.** The speckle model redistributes information between directions without changing how many there are:
  - Bright pixels are now noisier, so the largest eigenvalue falls from 49 500 to 31 800.
  - The count of directions above 100 rises from 50 to 54.
- **At step 200: 141, the band of 100 and more.**
  - This looks like the whole count, not a lower bound. It stopped rising at 141 from step 174, and all 141 had converged by step 177.
  - The other 59 Ritz values fell to 0.007 and below.
  - The images' degrees of freedom, Σ λ/(1+λ) over the Ritz values, come to 140.
- **Reading.**
  - Of the 201 438 white-noise parameters, the images determine about 140 combinations of `hidden_c` beyond what the prior gives. This is the "hundreds of degrees of freedom" experiment 1 asked for, at its low end.
  - Everything in `hidden_c` outside these directions comes from the prior alone. That bounds what any estimate from these images can resolve.
  - A fit restricted to the leading 141 directions would be a cheap alternative to 8a's full fit. It is not needed while 8a works.

### Step 5, experiment 9: does experiment 8a's refinement work on other subjects? (criteria fixed before the runs, 5 Dec 2026)

Experiment 8a worked on subject 0. Experiment 9 runs it unchanged on subjects 1 and 2: evaluation subjects that neither the blood-volume prior (heads from seed 10000) nor the method's design has seen. The runs of `outputs/sim3d_seeds` used an older config (hash 06c1…, not the current f1bb…), so each subject is simulated again and its operators exported (`scripts/adroit/subject3d.slurm`, about 40 min on 32 CPUs). Then come the refinement (`SEED=<n> EXTRA_ARGS="--noise signal"`, 3 ray updates of 30 evaluations, about 2 h on a GPU) and the scores of its start and final operators (`scripts/adroit/score_operators.slurm`).

Per subject, with experiment 4's primary score (PSF correlation of the re-traced final operator with `op_skull_das`): **works** at 0.79 or more, **partial** from 0.6 to 0.79, **fails** below 0.6.
- **The method generalises** if both subjects work.
- **Subject-dependent** if one works and one does not; the subjects' skulls (thickness, `hidden_c`'s RMS, the CT-visible start) are then compared.
- **It does not generalise** if neither works: subject 0 was a lucky case.

Reported without a threshold: the CT-visible start's PSF correlation, the estimate's correlation with `hidden_c`, the evidence of the final against the true skull's, and the noise-free MAP R² of the start, the final and the CT formula's operator.

**Result (Adroit jobs 3510092 and 3510095, refinements; 3510093 and 3510096, scores; commit bc22cb0; 1.8 h and 1.9 h on a GPU): the method generalises. Both subjects work (0.895 and 0.939).**

| Subject | Start PSF | Final PSF | Verdict | `hidden_c` correlation | RMS error / field RMS [m/s] | Speckle evidence per image, final / true |
|---|---|---|---|---|---|---|
| 0 (experiment 8a) | 0.468 | 0.942 | works | 0.83 | 141 / 260 | 3580 / 3576 |
| 1 | 0.727 | **0.895** | **works** | 0.60 | 174 / 213 | 4951.4 / 4940.0 |
| 2 | 0.490 | **0.939** | **works** | 0.67 | 197 / 260 | 3717.0 / 3707.2 |

PSF correlation of each ray update's frozen operator, with the correlation with `hidden_c` after it:

| Subject | Update 1 | Update 2 | Update 3 |
|---|---|---|---|
| 1 | 0.913 (0.64) | 0.905 (0.60) | 0.895 (0.60) |
| 2 | 0.888 (0.71) | 0.943 (0.70) | 0.941 (0.67) |

Noise-free MAP R² (map correlation in brackets), `scripts/score_operators3d.py`:

| Subject | CT formula (PSF) | CT-visible start | Final |
|---|---|---|---|
| 0 | 0.595 (0.404) | 0.414 | **0.775** |
| 1 | 0.773 (0.548) | 0.669 | **0.855** (0.92) |
| 2 | 0.640 (0.386) | 0.758 | **0.854** (0.92) |

Reading:
- **The estimate generalises by its primary score**, and the reconstruction follows: the final operator gives the best noise-free MAP on all three subjects (0.78 to 0.86), above both the CT formula and the CT-visible start.
- **The speed itself is recovered less well on the new subjects** (correlation 0.60 and 0.67 against subject 0's 0.83). The operator is matched better than the speed: different skulls give nearly the same images, which is 6b's finding (about 140 determined directions out of many more).
- **On subject 1 the updates after the first make things slightly worse** (0.913 to 0.895, correlation 0.64 to 0.60), and on both subjects the final skull's evidence is above the true skull's (by 11 and 10 per image). The fit is already past the truth by the evidence: it is fitting noise or the blood prior's mismatch with this subject. Experiment 10's oracles say which of the two.
- **Single noisy images still do not depend on the operator** (noisy MAP R² 0.007 to 0.026 on every row, the true one included), as on subject 0.

### What a better skull buys in reconstruction (step 2 of the next steps, 5 Dec 2026)

Experiment 4's start and final operators, with experiment 2's path operators as a reference curve, through the existing reconstructions of subject 0. No criterion was fixed beforehand: this measures, it does not gate.

**Gaussian-prior MAP** (`scripts/score_operators3d.py`, Adroit job 3509023, commit f012c88; one gain and the noise level from the data):

| Operator | PSF corr | Noise-free R² | map r | Noisy R² | Noisy map r |
|---|---|---|---|---|---|
| CT formula (exported) | 0.404 | 0.595 | 0.75 | 0.028 | 0.61 |
| CT-visible (experiment 4's start) | 0.468 | 0.414 | 0.61 | 0.011 | 0.42 |
| **Experiment 4's final** | 0.602 | **0.469** | 0.66 | 0.006 | 0.38 |
| σ = 3 mm | 0.664 | 0.457 | 0.65 | 0.009 | 0.39 |
| a = 0.5 | 0.697 | 0.464 | 0.65 | 0.009 | 0.40 |
| σ = 2 mm | 0.790 | 0.506 | 0.69 | 0.009 | 0.38 |
| a = 0.75 | 0.879 | 0.633 | 0.78 | 0.009 | 0.39 |
| σ = 1 mm | 0.958 | 0.701 | 0.82 | 0.008 | 0.37 |
| a = 0.9 | 0.975 | 0.831 | 0.90 | 0.008 | 0.38 |
| True | 1 | 1.000 | 1.00 | 0.008 | 0.38 |

**Diffusion by projection** (`scripts/recon3d_dps.py --operators`, Adroit job 3509024, A40; noise-free images; each operator with the CT-guided row's recipe):

| Operator | PSF corr | R² | map r | Dice |
|---|---|---|---|---|
| CT formula | 0.404 | 0.026 | 0.37 | 0.09 |
| CT-visible | 0.468 | 0.058 | 0.37 | 0.05 |
| **Experiment 4's final** | 0.602 | **0.129** | 0.45 | 0.24 |
| σ = 2 mm | 0.790 | 0.157 | 0.53 | 0.11 |
| a = 0.75 | 0.879 | 0.178 | 0.57 | 0.26 |
| σ = 1 mm | 0.958 | 0.119 | 0.41 | 0.05 |
| Oracle (true operator, Tikhonov update) | 1 | 0.995 | 1.00 | 1.00 |

Reading:
- **Noise-free, the reconstruction gains little until the operator is nearly exact.** MAP R² rises 0.41 to 0.51 between PSF 0.47 and 0.79, then to 0.70 at 0.958 and 0.83 at 0.975. Experiment 4's estimate gains 0.055; diffusion doubles (0.058 to 0.129).
- **PSF correlation is not the whole story.** The CT formula's operator has the lowest PSF correlation (0.404) and the best MAP R² below PSF 0.88 (0.595). Something it gets right (the gain pattern over the voxels, perhaps) matters to the MAP and not to the PSF score. To examine.
- **With noise, single-image MAP reconstructions do not depend on the operator:** R² about 0.01 and map r about 0.38 for every operator, the true one included. The noise, not the skull, limits them; pooled scores and the signal-dependent noise model are needed before a better skull can show there.
- **The diffusion recipe, not the operator, limits the diffusion rows:** with a near-exact operator (σ = 1 mm) it gets 0.119 against the MAP's 0.70, and it is not monotone in the PSF correlation. The CT-guided recipe (calibrated operator, Gaussian update at the D-033 mismatch level) is what to change; the oracle row uses the Tikhonov update.

**With experiment 8's estimates** (Adroit jobs 3509887, MAP, and 3509888, diffusion; commit c75d798; same recipes as above):

| Operator | PSF corr | Noise-free MAP R² | MAP map r | Noisy MAP R² | Diffusion R² | Diffusion map r |
|---|---|---|---|---|---|---|
| Experiment 4's final | 0.602 | 0.469 | 0.66 | 0.006 | 0.129 | 0.45 |
| **8a final** | 0.942 | **0.775** | 0.87 | 0.007 | **0.166** | 0.48 |
| **8b final** | 0.942 | **0.773** | 0.87 | 0.007 | **0.175** | 0.50 |
| B3 final (noise-free images; job 3510246) | 0.960 | 0.750 | 0.85 | 0.006 | not run | not run |
| σ = 1 mm (reference) | 0.958 | 0.701 | 0.82 | 0.008 | 0.119 | 0.41 |
| True | 1 | 1.000 | 1.00 | 0.008 | 0.994 (oracle) | 1.00 |

- **The noise-free MAP gains 0.31 R²** over experiment 4's estimate (0.469 to 0.775), and beats the σ = 1 mm reference (0.701), although its PSF correlation is a little lower. PSF correlation again misses part of what the reconstruction uses, as with the CT formula.
- **Single noisy images still do not depend on the operator** (R² about 0.007 for every row). Pooled or averaged noisy reconstructions are needed before the better skull can show with noise.
- **Diffusion improves a little** (0.129 to 0.17) and stays limited by its recipe.

### Proposal: diffusion priors in the skull fit (6 Dec 2026; for the user's decision, nothing run)

The user asked whether the skull fit and the diffusion reconstruction could be combined through guidance, as blind inverse problems do. Three ways are published. Which one suits this problem depends on which unknown the diffusion prior describes.

**Published ways to combine them.**

| Method | How it handles the unknown operator | Where it was shown |
|---|---|---|
| Joint guided sampling: BlindDPS ([Chung et al. 2023](https://arxiv.org/abs/2211.10656)), GibbsDDRM ([Murata et al., ICML 2023](https://proceedings.mlr.press/v202/murata23a.html)) | Two reverse diffusions run in parallel, one for the image and one for the operator. Each step's measurement likelihood couples them. GibbsDDRM alternates the two (a partially collapsed Gibbs sampler). | Blind deblurring, dereverberation |
| Diffusion EM: Fast Diffusion EM ([Laroche et al. 2024](https://arxiv.org/abs/2309.00287)), LatentDEM ([Bai et al. 2024](https://arxiv.org/abs/2407.01027)) | E-step: draw diffusion posterior samples of the image under the current operator. M-step: refit the operator to maximise the likelihood averaged over those samples. | Blind deblurring, 3D sparse-view reconstruction |
| Evidence with a diffusion prior, by EM ([Rozet et al., NeurIPS 2024](https://arxiv.org/abs/2405.13712)) | Learns a diffusion prior by maximising the evidence of the observations, with a known operator. Shows that EM needs accurate posterior samples, and adds a sampler built for it (moment matching posterior sampling, MMPS). | Corrupted CIFAR-10, accelerated MRI |

**What this problem has that those do not.**
- **One skull is shared by 120 images, and each image's blood volume is nearly undetermined.** Single-image MAP R² is about 0.01 even with the true operator. The skull information comes from pooling the images, which the Gaussian evidence does exactly.
- **D-035 already chose integration over joint estimation,** because joint maxima prefer wrong blurs (Levin et al. 2009, 2011).
- **The Gaussian evidence already uses the blood prior's mean and covariance in full.** A diffusion blood prior can only add what lies beyond them: non-Gaussian structure such as thin vessels, sparsity and positivity.
- **This project's gradient-guided DPS failed with this operator.** Its rows span seven decades on the noise-floor scale (D-034, part 2). The working diffusion reconstruction (projection, DDNM) reaches only R² 0.12 to 0.18 on noise-free images, even with near-exact operators.
- **In the simulator, `hidden_c` is exactly Gaussian.** A diffusion prior on the skull cannot beat the Gaussian oracle here. Its value is that it drops the oracle's knowledge of `l` and `r2`, and that it gives posterior samples of the skull.

**Proposed order.**

1. **Bound the gain first (experiment 10, about 2 h per run on Adroit).**
   - Run 8a unchanged, except for the blood model in the evidence:
     - (10a) A Gaussian fitted to this subject's own 120 true blood volumes, instead of the training heads. This tests whether the prior's mismatch to this head limits the fit.
     - (10b) The true blood volumes known: the complete-data likelihood `y ~ N(g H x, diag v)`. This is cheaper than the evidence (no 4913 × 4913 Cholesky).
   - 10b is the upper bound for any method that estimates the blood better: diffusion EM, joint sampling, or anything else.
   - The truth is used only as an oracle bound here, never in a method.
   - Proposed reading, to be fixed before the run: blood-side diffusion is worth building only if 10b raises the correlation with `hidden_c` by at least 0.05 over 8a (to 0.876 or more), or the PSF correlation to 0.97 or more.
2. **If 10b shows headroom: diffusion EM on the blood, warm-started from 8a.**
   - E-step: projection-sampled (DDNM) posterior blood volumes of every image, under the current skull.
   - M-step: the existing frozen-ray L-BFGS on the complete-data likelihood, averaged over the samples.
   - The diffusion recipe must first give good posterior samples. Rozet et al. show that EM goes wrong with poor ones, and MMPS is their remedy.
   - Not before 10b, and not as joint guided sampling. Joint sampling repeats DPS's failure with this operator and the joint-maximum bias that D-035 avoided.
3. **Independently, and for realism: a diffusion prior on the skull, guided by the evidence.**
   - This is the second stage D-035 already planned. `recon.speed_prior`, conditioned on the CT, replaces the oracle Gaussian prior.
   - The guidance is the gradient of the Gaussian evidence that 8a already computes, with the blood still integrated out analytically.
   - Plain gradient steps may be badly scaled. If so, precondition by experiment 6b's Fisher eigenvectors, or follow the variable-metric guidance used for diffusion priors in full-waveform inversion.
   - It does not need step 1. It is the step that matters for real skulls, whose hidden speed is not a Gaussian field of known statistics.

### Step 5, experiment 10: what is knowing the blood volume worth? (criteria fixed before the runs, 6 Dec 2026)

The user chose step 1 of the proposal above. Experiment 8a is run again on subject 0, unchanged except for the blood-volume model of the fit (`--blood`):
- **Common settings:** noisy images, `--noise signal`, 3 ray updates of 30 evaluations.
- **10a (`--blood subject`):** the evidence with a Gaussian fitted to this subject's own 120 true blood volumes (100 components), instead of the training heads'. It is an oracle: the prior is fitted to the very volumes behind the images.
- **10b (`--blood known`):** the true blood volume of every image is given. The fit maximises the complete-data likelihood `y ~ N(g B x, diag(a + b ybar^2))` (`recon.evidence_torch.complete_data_log_likelihood`). No method can know the blood better, so 10b bounds every blood-side improvement: diffusion EM, joint sampling, or a better blood prior.
- **Scoring:** as in experiment 8. Each run's final scores use the training heads' prior.

Scores: the final re-traced operator's PSF correlation with `op_skull_das`, and the correlation of the estimate with `hidden_c` (8a: 0.942 and 0.826).
- **Blood-side diffusion is worth building** if 10b reaches a correlation with `hidden_c` of 0.876 or more (0.05 above 8a), or a PSF correlation of 0.97 or more. Below both, knowing the blood does not improve the skull. The limit is then the noise or the skull prior, and step 2 of the proposal is dropped.
- **The training heads' blood prior limits the fit** if 10a passes the same bar. A blood prior closer to the subject would then help, with or without diffusion.

Reported without a threshold: the noise parameters, the hidden speed's RMS error, and each update's frozen-operator scores.

**Result (Adroit jobs 3510649 and 3510650, refinements on A100s, 1.8 h and 1.7 h; 3510651 and 3510652, scores; commit bc22cb0): neither oracle passes. Knowing the blood does not improve the skull, so blood-side diffusion (step 2 of the proposal) is dropped.**

| Run | Final PSF | `hidden_c` correlation | RMS error [m/s] | Fitted `a`, `b` | Speckle evidence per image (training prior), final / true | Noise-free MAP R² |
|---|---|---|---|---|---|---|
| 8a (training heads' blood prior) | **0.942** | **0.826** | 141 | 0.0050, 0.585 | 3580 / 3576 | 0.775 |
| 10a (the subject's own blood prior) | 0.931 | 0.764 | 162 | 0.0051, 0.587 | 3565 / 3576 | **0.837** |
| 10b (blood known) | 0.920 | 0.748 | 166 | 0.0050, 0.595 | 3563 / 3576 | **0.837** |
| Bar | 0.97 | 0.876 | | | | |

Each update's frozen operator (PSF, then correlation with `hidden_c`):

| Run | Update 1 | Update 2 | Update 3 |
|---|---|---|---|
| 8a | 0.825 (0.71) | 0.933 (0.82) | 0.942 (0.83) |
| 10a | 0.802 (0.58) | 0.873 (0.72) | 0.931 (0.76) |
| 10b | 0.795 (0.60) | 0.882 (0.72) | 0.917 (0.75) |

Reading:
- **The verdict follows the pre-registered rule:** 10b is below both bars, so the blood is not what limits the skull at this noise level and with this budget. The limit is the noise, the skull prior or the fit itself.
- **Both oracles end slightly below 8a, and are still climbing at the last update** (10b: 0.795, 0.882, 0.917), where 8a had levelled off. With the blood known or tightly fitted, the objective is sharper and 3 updates of 30 evaluations have not converged. A longer run might pass 8a, but reaching the bar (0.05 above 8a's correlation) would need a much larger change than the last update's +0.02; not run.
- **Unlike 8a, neither oracle's final skull scores above the true skull's evidence.** With the subject's own blood, the fit no longer overshoots the truth. Experiment 9's overshoot on subjects 1 and 2 is then plausibly the training heads' blood prior: it moves the skull a little to explain blood patterns the prior finds unlikely.
- **The oracles' operators reconstruct better** (noise-free MAP R² 0.837 against 8a's 0.775) despite their lower PSF correlation, a third case of PSF correlation missing part of what the reconstruction uses.

### Step 5, experiment 11: the learned speed prior, guided by the images (criteria fixed before the run, 6 Dec 2026)

The user asked for step 3 of the proposal to be queued alongside experiment 10. It is the second stage of D-035: the oracle Gaussian prior on `hidden_c` is replaced by the conditional diffusion prior of the speed given the CT (`recon.speed_prior`), and the images guide its sampling.

**The prior** (never trained before; Adroit array 3510682 and job 3510683):
- 40 training heads (seeds 20000 to 20039), 8 probe poses each (`scripts/make_speed_prior_dataset.py`). These are never evaluation subjects, nor the blood prior's heads.
- The 4 highest seeds are held out.
- Trained for at most 110 min on a GPU (`scripts/train_speed_prior.py`). The job then draws 32 unguided samples for subject 0 and 8 for each held-out head (`scripts/sample_speed_prior.py`).
- The prior learns `c_true − c_ct` given the CT. That is both the CT formula's errors and `hidden_c`. It does not know the simulator's correlation length or r2, and it starts from the CT formula's map, not from the CT-visible speed.

**The trained prior (Adroit job 3510683, A100, 81 min; commit bc22cb0; the 39 dataset tasks of array 3510682 on the class partition).** It ran 20 000 steps, the step limit. Unguided draws of the speed in the skull [m/s] (`scripts/sample_speed_prior.py`, 250 steps; `outputs/speed_prior/seed0/metrics.json`):

| Head | RMS error, CT formula | RMS error, mean of draws | RMS error, median single draw | Median posterior std | 95% coverage | Mean speed: true / draws / CT formula |
|---|---|---|---|---|---|---|
| Subject 0 (32 draws) | 344 | 310 | 322 | 69 | 0.33 | 2465 / 2555 / 2330 |
| Held out 20036 (8 draws) | 351 | 295 | 307 | 64 | 0.36 | 2505 / 2563 / 2336 |
| Held out 20037 | 367 | 274 | 290 | 72 | 0.42 | 2562 / 2509 / 2331 |
| Held out 20038 | 328 | 270 | 279 | 75 | 0.40 | 2480 / 2539 / 2315 |
| Held out 20039 | 400 | 275 | 290 | 68 | 0.41 | 2637 / 2514 / 2338 |

- **The prior learns the CT formula's bias:** it removes most of the formula's mean error (about −150 m/s in the skull), and cuts the RMS error by 10 to 30% on every head. Over the whole box the RMS falls from about 170 to about 130 m/s.
- **It is not calibrated:** its spread (about 70 m/s) is far below its error (about 300), so the 95% band covers only a third to two fifths of the skull. Without the images, the draws do not see `hidden_c` (their correlation with it is 0.05 on average, within −0.03 and 0.16), as expected.
- **Its error in the skull is still above the CT-visible speed's** (310 against 260 on subject 0), the idealised start of experiments 8 to 10. Experiment 11 starts from the real CT's formula, a harder start.
- **The low-noise steps overfit late in training:** the held-out denoising loss at `v = 0.1` was lowest at step 11 000 (0.0283) and rose to 0.0483 at step 20 000, while the loss at `v = 0.5` and `0.9` kept falling or held. The script keeps the last weights, and experiment 11 runs with them as registered. Keeping the best held-out weights is a fix for the next training.

**The guided sampling** (`scripts/guide_skull_speed3d.py`, subject 0, draw 0) is plug-and-play diffusion sampling (DiffPIR, Zhu et al. 2023).
- **Schedule:** 12 reverse steps.
- **At each step:**
  - The denoiser's estimate `x0_hat` is replaced by the proximal maximiser of `n · log evidence − |x − x0_hat|² / (2(1 − ᾱ_t))`. This takes at most 8 L-BFGS evaluations, with the speckle noise fitted along.
  - The ancestral step then follows.
- **Evidence:** 8a's: noisy images, the training heads' blood prior, `--noise signal`.
- **Ray freezing:** rays are frozen at the first step and every 3 steps after, so 4 freezes in all.
- **Medium:** density, absorption and outline are the true ones, as in 8a.
- **Assumptions, to verify:**
  - The proximal variance `1 − ᾱ_t` assumes a unit-variance prior in model space.
  - 12 × 8 evaluations roughly matches 8a's budget (90).

**Scores** for three maps: the CT formula's (`start`), the denoiser's first estimate (`prior_mean`, the learned prior alone) and the final one. Each is re-traced and scored by:
- the PSF correlation with `op_skull_das`;
- the correlation of its hidden part (map minus the CT-visible speed) with `hidden_c`;
- the speed RMS error in the skull.

**Criteria**, with experiment 9's bands on the final PSF correlation:
- **Works** at 0.79 or more, **partial** from 0.6 to 0.79, **fails** below 0.6.
- **The images add to the learned prior** if the final PSF correlation exceeds `prior_mean`'s by at least 0.10.

Reported without a threshold:
- 8a's 0.942 and 0.826, for comparison. 8a had an oracle prior and the CT-visible start.
- The CT formula's start.
- The held-out heads' sample scores (from `sample_speed_prior.py`).
- The steps' evidence.

Noise-free MAP R² comes from `score_operators3d.py` on `op_start`, `op_prior_mean` and `op_final`.

One draw is run first. A failure is then read against the prior's own held-out quality before anything is changed.

**Result (Adroit job 3510779, A100, 2.1 h; score job 3510780; commit a1480c3; draw 0): fails. The guided estimate stays at the prior's own mean, so the images add nothing.**

| Map | PSF corr | `hidden_c` correlation | RMS error in skull [m/s] | Speckle evidence per image (fitted `b`) | Noise-free MAP R² (map r) |
|---|---|---|---|---|---|
| CT formula (`start`) | 0.407 | −0.06 | 344 | 3134 (0.83) | 0.529 (0.70) |
| Prior mean (`prior_mean`) | 0.469 | 0.05 | 301 | 3204 (0.80) | 0.437 (0.63) |
| **Final** | **0.462** | 0.13 | 302 | 3341 (0.71) | 0.474 (0.66) |
| True skull | 1 | 1 | 0 | 3576 (0.585) | 1 |
| 8a (oracle Gaussian prior, CT-visible start) | 0.942 | 0.83 | 141 | 3580 (0.585) | 0.775 |

- **Fails** (0.462 < 0.6). **The images add nothing** to the learned prior: 0.462 against `prior_mean`'s 0.469, short of the +0.10 bar.
- **Read against the prior's quality, as registered:** the prior itself does what its held-out scores said (skull RMS 344 to 301 m/s, the CT formula's bias removed). The failure is in the guidance: the estimate never leaves the prior's mean.
- **Each proximal step barely moves:** the RMS move per step is 0.008 to 0.014 in model units, 2 to 4 m/s (`speed_scale` 300), against 8a's hidden field of about 200 m/s RMS. Within a step the evidence does rise (for example 3171 to 3310 at step 0), but the next denoiser estimate returns to the prior's mean (the anchors' evidence stays at 3170 to 3240 through step 10). Over 96 evaluations in all, the final map's evidence (3341) stays far below 8a's or the true skull's (3576).
- **Two likely causes, not yet tested:**
  1. **The optimiser restarts cold at every step.** `proximal_lbfgs` builds a new `torch.optim.LBFGS` each time, whose first step is scaled by `1 / |gradient|_1`. On a 64³ voxel map with an objective of about 4·10⁵, that step is tiny, and 8 evaluations leave no room to build curvature. 8a ran 30 evaluations per restart, on a whitened variable `z`.
  2. **Raw voxels are badly conditioned:** 8a's variable was white noise under its prior, which preconditions the fit. Here `x` is the raw voxel residual, and the prior only acts through the anchor.
- **Not a verdict on the learned prior.** A fix would precondition the proximal step (step in a smooth basis, or warm-start L-BFGS across steps) and give it the budget 8a needed. That is a new experiment (11b) to pre-register.

### Step 5, experiment 11b: the guided prior with 8a's preconditioned step (criteria fixed before the run, 6 Dec 2026)

The user asked for 11b after experiment 11's failure. It tests the diagnosis above: that the proximal step, not the learned prior, kept the estimate at the prior's mean. One change of method and two of budget, all else as in experiment 11 (checkpoint, subject 0, draw 0, evidence, noise model):
- **Step variable** (`--step-basis skull`): the proximal step is `x − x0_hat = std · F z / speed_scale`, over 8a's white noise `z` (`recon.skull_speed3d.proximal_lbfgs` with `basis`). The step lives in the skull, at the simulator's correlation length, and is preconditioned as in 8a. The penalty stays the proximal one, `|x − x0_hat|² / (2 (1 − ᾱ_t))`, with no Gaussian prior term: the learned prior is still the only prior, but the step's basis knows 8a's oracle statistics (`l` and `r2`).
- **Budget:** 6 reverse steps of 30 evaluations each (8a's 30 per restart), rays refrozen every 2 steps (3 freezes, as 8a's 3 updates): 180 evaluations, about 3.5 h on an A100 (job time raised to 5.5 h).

**Criteria**, the same as experiment 11:
- **Works** at a final PSF correlation of 0.79 or more, **partial** from 0.6 to 0.79, **fails** below 0.6.
- **The images add to the learned prior** if the final PSF correlation exceeds `prior_mean`'s by at least 0.10.
- **The diagnosis holds** if the RMS move per step exceeds 10 times experiment 11's (0.14 in model units, 40 m/s) at the first step. If the steps move but the final map still returns to the prior's mean (anchor evidence flat between steps), the cause is the prior's overconfidence (spread 70 m/s against an error of 300), not the step.

Reported without a threshold: each step's move, anchor and estimate scores and evidence; noise-free MAP R² of the three maps (`score_operators3d.py`); 8a's 0.942 and 0.826 for comparison.

**Result (Adroit job 3511198, A100, 3.4 h; score job 3511199; commit 97c761b; draw 0): works (0.801). The images add to the learned prior (+0.33), and the diagnosis holds.**

| Map | PSF corr | `hidden_c` correlation | RMS error in skull [m/s] | Gain [dB] | Speckle evidence per image (fitted `b`) | Noise-free MAP R² (map r) |
|---|---|---|---|---|---|---|
| CT formula (`start`) | 0.407 | −0.06 | 344 | −12.9 | 3134 (0.83) | 0.529 (0.70) |
| Prior mean (`prior_mean`) | 0.469 | 0.05 | 301 | −3.9 | 3204 (0.80) | 0.437 (0.63) |
| **Final** | **0.801** | 0.54 | 233 | −0.1 | 3559 (0.595) | **0.778** (0.87) |
| True skull | 1 | 1 | 0 | 0 | 3576 (0.585) | 1 |
| 8a (oracle Gaussian prior, CT-visible start) | 0.942 | 0.83 | 141 | | 3580 (0.585) | 0.775 (0.87) |
| Experiment 11 (voxel step) | 0.462 | 0.13 | 302 | | 3341 (0.71) | 0.474 (0.66) |

Each step (the anchor is the denoiser's estimate before the proximal step):

| Step | `1 − ᾱ_t` | Anchor: correlation, RMS [m/s] | Estimate: correlation, RMS | Move (model units) | Evidence, first → last evaluation |
|---|---|---|---|---|---|
| 0 | 1.00 | 0.05, 301 | 0.36, 259 | **0.161** | 3171 → 3502 |
| 1 | 0.91 | 0.32, 265 | 0.46, 247 | 0.102 | 3365 → 3519 |
| 2 | 0.66 | 0.44, 247 | 0.53, 234 | 0.070 | 3487 → 3550 |
| 3 | 0.35 | 0.50, 238 | 0.53, 233 | 0.038 | 3532 → 3555 |
| 4 | 0.10 | 0.53, 236 | 0.54, 233 | 0.017 | 3548 → 3560 |
| 5 | 0 | 0.54, 233 | 0.54, 233 | 0.000 | 3560 → 3560 |

- **Works** (0.801 ≥ 0.79), from the real CT's formula. **The images add** 0.33 to the learned prior's 0.469 (bar: 0.10). **The diagnosis holds:** the first move is 0.161 (bar 0.14), 11 to 20 times experiment 11's.
- **The prior keeps what the data found.** Each step's anchor starts near the last estimate (0.32 after 0.36, 0.44 after 0.46, and so on) instead of returning to the prior's mean as in experiment 11. The overconfidence of the prior (spread about 70 m/s) did not undo the guidance.
- **Its reconstruction matches 8a's** (noise-free MAP R² 0.778 against 0.775) although its PSF correlation (0.801) and speed (correlation 0.54, RMS 233 m/s) are well below 8a's. This is a fourth case of PSF correlation missing what the reconstruction uses (open item). Part of it may be the gain: the guided map's operator is within 0.1 dB of the true gain, where the CT formula's is 13 dB too dim.
- **It does not reach 8a's speed estimate.** 8a had two oracles 11b lacks (the simulator's field statistics as its prior, and the CT-visible start), and 11b's evidence (3559) stays below the true skull's (3576) while 8a's passed it. More steps or evaluations, or a second draw, could close some of the gap. Its step basis still borrows 8a's correlation length.

### Step 5, experiment 12: the diffusion reconstruction with the evidence's noise level (criteria fixed before the run, 6 Dec 2026)

The user asked to fix the blood diffusion recipe, step 2 of the path toward one joint sampler (skull and blood together), after experiment 11b was submitted. With a near-exact operator, diffusion by projection scored a noise-free R² of 0.12 to 0.17 where the Gaussian MAP scored 0.70 to 0.78 ("What a better skull buys in reconstruction").

**Diagnosis, before any diffusion run** (linear algebra on the Mac, subject 0, noise-free `skull_das` images, `scripts/recon3d_dps.py`'s calibration). The two methods choose their noise level by different rules:
- **Diffusion (D-034 recipe):** the misfit of the GCV-Tikhonov fit with the model operator (`mismatch_sigma`, the D-033 rule).
- **MAP (`score_operators3d.py`):** maximum evidence (`operator_evidence`).

| Operator | Mismatch σ | Evidence σ | Ratio | MAP R² at the mismatch σ | MAP R² at the evidence σ |
|---|---|---|---|---|---|
| True | 7.9e-9 | 2.2e-9 | 0.28 | 1.000 | 1.000 |
| 8a final | 3.7e-4 | 6.3e-3 | 16.8 | **0.257** | **0.775** |
| CT formula | 4.2e-3 | 9.4e-2 | 22.4 | **0.155** | **0.595** |

The Tikhonov fit absorbs most of the model operator's mismatch into a wrong volume, so its misfit is 17 to 22 times smaller than the mismatch really is. A gain built on it trusts the data far too much, and even the MAP falls from 0.775 to 0.257 with it. The diffusion's 0.17 is about that level. The diagnosis is that the noise level, not the network, limits the diffusion rows.

**The run** (`scripts/recon3d_dps.py --noise-level evidence`, `scripts/adroit/recon3d_dps.slurm`, one GPU): the projection's update `K` is the linear-Gaussian gain at the evidence's noise level, and the operator's gain is the evidence's (`operator_evidence`, shared with `score_operators3d.py`). Everything else is the D-034 recipe: 50 steps, 4 samples per image, shared noise, noise-free `skull_das` images. The same job writes the MAP at that noise level, so both come from one calibration. Operators:
- Subject 0: the CT formula's (`pred_skull_das`) and 8a's final.
- Subjects 1 and 2: the CT formula's and experiment 9's final.

**Criteria**, on the fitted operators (8a's, experiment 9's), noise-free panel (`recon.metrics.reconstruction_panel`):
- **The recipe is fixed** if diffusion's R² is within 0.075 of the MAP's on each of the three subjects (subject 0: at least 0.700).
- **Diffusion improves on the MAP** (D-034: a method improves only if no column gets clearly worse) on a subject if none of R², map correlation, rank correlation and half-maximum Dice is lower by more than 0.02, the centroid error is not larger by more than 1 mm, and at least one of the four scores is higher by 0.05 or more. If it improves on at least 2 of the 3 subjects, diffusion is worth carrying into a joint skull-and-blood sampler (step 3). Otherwise the Gaussian MAP stays the reconstruction, and a joint sampler would use the Gaussian blood model already in the evidence.

Reported without a threshold: the CT formula's rows, the peak error (an arg-max on a 1 mm grid, too jumpy to gate on), the prior-only and oracle rows, and the subject-0 rows of the old recipe for comparison.

**Added before the jobs started (6 Dec, after the user noted that the fitted skull's MAP map is jagged where the truth is smooth):** each row's roughness is also reported, without a threshold. Roughness is the mean squared first difference of the task-minus-rest map over its mean square; the truth's is 1.28. The diagnosis behind it (Mac, subject 0, noise-free, not a registered experiment):

| MAP with 8a's operator | R² | Roughness | Share of the error inside the prior's 100 components |
|---|---|---|---|
| True operator (reference) | 1.000 | 1.28 | — |
| Evidence σ (the scored MAP) | 0.775 | 1.76 | 0.24 |
| σ × 3 | 0.807 | 1.39 | 0.36 |
| σ × 10 | 0.785 | 1.22 | 0.49 |
| Isotropic floor / 100 | 0.706 | 1.19 | 0.59 |
| 300 components | 0.787 | 1.58 | 0.27 |

- With the true operator the map is exactly as smooth as the truth, so the jaggedness comes from the fitted operator's remaining mismatch, amplified by the inversion.
- 76% of the error lies outside the prior's 100 principal components, in its isotropic floor. That floor's variance per voxel (1.1e-4) is far above the components' (1.7e-6 on average): the Gaussian prior treats voxel-by-voxel variation as likely, so the mismatch is explained by voxel-scale texture.
- More regularisation smooths the map and even raises R² (σ × 3: 0.807), but σ × 3 is chosen here by looking at the truth. Shrinking the floor smooths it but loses the 18% of the true change the 100 components cannot represent (R² 0.706).
- A prior that knows blood-volume changes are spatially coherent should avoid both. The diffusion prior is that candidate, unless the projection's Gaussian update (which carries the same floor) puts the texture back.

**Result (Adroit jobs 3511231, 3511232, 3511233, A100, 2.5 min each; commit 7499d53; roughness and spread from `outputs/dps_evidence/roughness.json`): the recipe is not fixed, and diffusion does not improve on the MAP. The Gaussian MAP stays the reconstruction.**

Fitted operators (8a's for subject 0, experiment 9's for subjects 1 and 2), noise-free; MAP and diffusion from the same calibration:

| Subject | Method | R² | Map r | Rank r | Dice | Centroid [mm] | Roughness (truth) | Per-image spread (truth 0.86) |
|---|---|---|---|---|---|---|---|---|
| 0 | MAP | **0.775** | 0.869 | 0.695 | 0.50 | 0.76 | 1.76 (1.28) | 0.86 |
| 0 | Diffusion | 0.142 | 0.838 | 0.616 | 0.36 | 0.58 | 1.97 | 2.38 |
| 1 | MAP | **0.855** | 0.915 | 0.756 | 0.70 | 0.51 | 1.51 (1.23) | 0.86 |
| 1 | Diffusion | 0.241 | 0.866 | 0.693 | 0.41 | 0.44 | 1.87 | 1.84 |
| 2 | MAP | **0.854** | 0.915 | 0.713 | 0.43 | 0.50 | 1.43 (1.10) | 0.86 |
| 2 | Diffusion | 0.226 | 0.868 | 0.597 | 0.31 | 0.40 | 1.90 | 1.91 |

The per-image spread is the RMS of each task image's deviation from the task mean, over the RMS of the change map. The truth's activity varies from image to image (0.86). The MAP, a linear map, keeps that ratio exactly.

- **Recipe fixed: no.** Diffusion's R² is 0.14 to 0.24, 0.61 to 0.63 below the MAP's on every subject (bar: within 0.075).
- **Diffusion improves on the MAP: no**, on all three subjects (R², rank correlation and Dice are all clearly lower).
- **What the evidence's noise level did fix is the average pattern:** with 8a's operator, diffusion's map correlation rose from 0.48 (old recipe, job 3509888) to 0.84, close to the MAP's 0.87. Its R² did not move (0.166 to 0.142).
- **Why R² stays low: diffusion invents image-to-image variation.** Each image's reconstruction deviates from the task mean 2 to 4 times more than the truth does (spread 1.8 to 3.7, against 0.86). R² scores every held-out image's change, so this variation costs it most of its score, while the task-mean map (map correlation) is nearly right. With the true operator and the Tikhonov update (oracle) the spread is the truth's (0.86 to 0.98) and R² is 0.86 to 0.99, so it appears with model operators only.
- **Diffusion does not remove the jaggedness; it adds to it** (roughness 1.87 to 1.97, against the MAP's 1.43 to 1.76 and the truth's 1.10 to 1.28). The projection's Gaussian update carries the prior floor's voxel-scale texture into every step, the risk named above. With this data step the learned prior cannot smooth the map.

What this leaves open (not run): a data step that pulls only along the directions the images determine (DDNM's range/null-space split with a regularised pseudo-inverse), more samples per image (4 now) to separate sampling noise from the spread, and a reconstruction that shares the baseline across the 120 images (`x_k = baseline + a_k · pattern`), which would constrain the image-to-image variation directly, for the MAP too.

### Step 5, experiment 13: a data step that leaves the rest to the prior, and more samples (criteria fixed before the runs, 6 Dec 2026)

The user approved both of experiment 12's open directions that are changes to the diffusion's recipe. Everything not named here is experiment 12's: evidence noise level and gain, 50 steps, shared noise, noise-free `skull_das` images, subjects 0 to 2 with the CT formula's and the fitted operators (8a's, experiment 9's). Three configurations, each one GPU job over the three subjects (`scripts/recon3d_dps.py`):
- **13a, more samples:** the Gaussian update as in experiment 12, 16 samples per image instead of 4. It asks whether the image-to-image spread is the Monte Carlo error of a 4-sample mean.
- **13b, the data step:** the update from the prior's isotropic version (`--update isotropic`, `recon.volume_inverse.isotropic_prior`), 4 samples. This is a Wiener filter: each direction of the operator's singular basis is taken from the data in proportion to how well the images determine it, `s²τ² / (s²τ² + σ²)`, and the rest of the denoised estimate is left to the diffusion prior (DDNM's range/null-space split, softened by the noise level). Unlike experiment 12's update, it does not carry the Gaussian prior's floor texture into the step. It asks whether that update put the roughness back.
- **13c, both:** the isotropic update with 16 samples. This is the primary configuration.

The panel now also reports `roughness` and `image_spread` (`recon.metrics.map_roughness`, `image_spread`, unit-tested; experiment 12's definitions) for every row, the truth's included.

**Criteria**, on the fitted operators (experiment 12's values in brackets):
- **13a: sampling noise explains the spread** if the excess spread of diffusion (its spread minus the truth's) falls by at least 40% from experiment 12's on every subject (excess 1.52, 0.98, 1.05). Pure Monte Carlo error would fall by 50%: a 16-sample mean has half the error of a 4-sample mean.
- **13b: the Gaussian update put the roughness back** if diffusion's roughness falls below the MAP's on at least 2 of the 3 subjects (MAP 1.76, 1.51, 1.43).
- **13c, the verdict on the recipe:** experiment 12's criteria unchanged.
  - **The recipe is fixed** if diffusion's R² is within 0.075 of the MAP's on each subject (MAP 0.775, 0.855, 0.854).
  - **Diffusion improves on the MAP** under D-034's rule on at least 2 of the 3 subjects. "Clearly" means as in experiment 12: none of R², map correlation, rank correlation and Dice lower by more than 0.02, centroid error not worse by more than 1 mm, and one of the four higher by 0.05 or more. Only then is diffusion carried into a joint skull-and-blood sampler.

Reported without a threshold: every configuration's full panel (CT rows too), and the R² of 13a and 13b.

**Result (Adroit jobs 3511412, 3511413, 3511414; commit e14aca8; 8 to 14 min each on an A100; `outputs/dps_exp13/<config>/seed<n>/dps_scores.json`).** Fitted operators, subjects 0 / 1 / 2. The MAP is 0.775 / 0.855 / 0.854 R², roughness 1.76 / 1.51 / 1.43; the truth's spread is 0.858.

| Configuration | Spread (excess; fall from exp. 12) | Roughness | R² (gap to the MAP) |
|---|---|---|---|
| exp. 12: Gaussian update, 4 samples | excess 1.52 / 0.98 / 1.05 | 1.97 / 1.87 / 1.90 | 0.14 / 0.24 / 0.23 |
| 13a: Gaussian, 16 samples | 1.47 / 1.22 / 1.22 (0.61 / 0.36 / 0.36; −60% / −63% / −66%) | 1.97 / 1.87 / 1.89 | 0.33 / 0.47 / 0.48 (0.45 / 0.38 / 0.37) |
| 13b: isotropic, 4 samples | 2.12 / 1.74 / 1.82 (1.26 / 0.88 / 0.96; −17% / −10% / −9%) | 2.27 / 2.26 / 2.37 | 0.17 / 0.25 / 0.22 (0.61 / 0.61 / 0.63) |
| 13c: isotropic, 16 samples | 1.37 / 1.21 / 1.18 (0.51 / 0.35 / 0.32; −66% / −64% / −70%) | 2.28 / 2.27 / 2.36 | 0.35 / 0.44 / 0.46 (0.43 / 0.41 / 0.40) |

- **13a: passes.** The excess spread fell by 60%, 63% and 66% (bar 40% on every subject). The image-to-image spread of experiment 12 was mostly Monte Carlo error of the 4-sample mean, as a 16-sample mean's halved error predicts.
- **13b: fails.** The isotropic update's roughness is 2.27, 2.26 and 2.37. That is below the MAP's (1.76, 1.51, 1.43) on no subject, and above experiment 12's Gaussian update (1.97, 1.87, 1.90). The Gaussian prior's floor texture is not what roughens diffusion. The Wiener step, which leaves more to the diffusion prior, makes it rougher.
- **13c: the recipe is not fixed.** R² is 0.43, 0.41 and 0.40 below the MAP's (bar 0.075). Diffusion does not improve on the MAP on any subject: R², map correlation (−0.06 to −0.09), rank correlation (−0.10 to −0.19) and Dice (−0.15 to −0.39) are all clearly lower. **The Gaussian-prior MAP stays the reconstruction; D-034 unchanged; no joint skull-and-blood sampler.**
- Reported without a threshold: 13a's R² (0.33, 0.47, 0.48) is the best diffusion has reached through a fitted skull, up 0.19 to 0.25 from experiment 12's. The CT-formula rows follow the same pattern (13a R² 0.12 / 0.21 / 0.15).

**Reading.**
1. Two things kept diffusion's R² low, and only one is fixed. Sampling error (13a) explained about half of the R² gap: 16 samples cut the excess spread by about 60% and raised R² by about 0.2.
2. What remains is in the samples' common part: every sample carries the same fine texture (roughness unchanged at 1.9 with 16 samples), so more samples do not remove it.
3. With the true operator the same sampler scores like the truth (R² 0.98 to 1.00). So the texture is how this sampler turns the fitted operator's remaining mismatch into structure. The Wiener step makes it worse because it leaves more of the estimate to the prior's denoiser, which sharpens what the data step put in.
4. **Left open:** treating the operator's remaining error as part of the noise in the data step, for example the operator averaged over 11b's skull samples or a mismatch covariance. This is a new recipe and would need its own pre-registration.

### Blood reconstructions scored for 3D structure (D-036; reported without thresholds, 6 Dec 2026)

**Question (the user's):** R^2 compares voxel by voxel; does a score of the blood volume's 3D structure rank the approaches differently?

**Scores:** D-036's Fourier shell correlation resolution and 3D SSIM, each for the task-minus-rest map and pooled over every image. Next to them: R^2, map correlation and roughness, and the FSC curves and per-shell power ratios.

**Rows:** `scripts/score_structure3d.py` on subjects 0 to 2, all in the noise-free control:
- the truth;
- the sensor's own images;
- the Gaussian-prior MAP with the true operator, the CT formula's and the fitted operator (8a and 9; on subject 0 also 11b's), each at the evidence's noise level and at 3 times it (the smoother MAP found while diagnosing the fitted map's jaggedness);
- experiment 12's diffusion samples (CT formula, fitted and oracle operators).

Experiment 13's samples are added when they land.

**Reading:** descriptive; no threshold and no verdict. The scores' parameters are the published ones (D-036).

A first look on subject 0, run on the Mac while writing the code:
- the map's FSC sits at the grid's limit (2.1 mm) for every MAP with a non-CT operator;
- on the 17-voxel side there are only 8 shells, so the 0.5 criterion separates only coarse failures there;
- the criterion stays, and the curves are reported with it.

**Result (Adroit job 3511428, class partition, commit 5eb2810, 2 min; `outputs/structure3d/seed{0,1,2}.json`; figure `outputs/figures/structure3d_scores.png` on the Mac).** Subjects 0 / 1 / 2:

| Row | R² | FSC map, mm | FSC frames, mm | SSIM map | SSIM frames | Roughness |
|---|---|---|---|---|---|---|
| truth | 1 / 1 / 1 | 2.1 / 2.1 / 2.1 | 2.1 / 2.1 / 2.1 | 1 / 1 / 1 | 1 / 1 / 1 | 1.28 / 1.23 / 1.10 |
| sensor images | 0.32 / 0.26 / 0.45 | 4.6 / 4.9 / 3.8 | 4.6 / 4.8 / 3.8 | 0.67 / 0.49 / 0.70 | 0.64 / 0.47 / 0.75 | 1.59 / 1.21 / 1.28 |
| MAP, CT formula | 0.60 / 0.77 / 0.64 | 2.4 / 2.3 / 2.8 | 2.4 / 2.3 / 2.8 | 0.47 / 0.46 / 0.56 | 0.75 / 0.73 / 0.81 | 1.22 / 1.21 / 0.82 |
| MAP, CT formula, noise ×3 | 0.68 / 0.81 / 0.69 | 2.4 / 2.3 / 2.7 | 2.4 / 2.3 / 2.7 | 0.60 / 0.53 / 0.65 | 0.84 / 0.79 / 0.87 | 0.93 / 0.96 / 0.76 |
| MAP, fitted (8a/9) | 0.78 / 0.86 / 0.85 | 2.1 / 2.1 / 2.1 | 2.1 / 2.1 / 2.1 | 0.85 / 0.86 / 0.92 | 0.93 / 0.93 / 0.96 | 1.76 / 1.51 / 1.43 |
| MAP, fitted, noise ×3 | 0.81 / 0.89 / 0.88 | 2.1 / 2.1 / 2.1 | 2.1 / 2.1 / 2.1 | 0.75 / 0.81 / 0.89 | 0.91 / 0.93 / 0.96 | 1.39 / 1.16 / 1.04 |
| MAP, fitted (11b; subject 0) | 0.78 | 2.4 | 2.4 | 0.72 | 0.89 | 1.71 |
| diffusion, CT formula (exp 12) | 0.04 / 0.07 / 0.05 | 2.8 / 2.3 / 2.7 | ∞ / ∞ / ∞ | 0.58 / 0.48 / 0.61 | 0.43 / 0.26 / 0.54 | 1.58 / 1.45 / 0.96 |
| diffusion, fitted (exp 12) | 0.14 / 0.24 / 0.23 | 2.1 / 2.3 / 2.3 | 3.9 / 3.2 / 3.5 | 0.65 / 0.61 / 0.71 | 0.44 / 0.35 / 0.58 | 1.97 / 1.87 / 1.90 |
| diffusion, true skull (exp 12) | 0.99 / 0.86 / 0.99 | 2.1 / 2.1 / 2.1 | 2.1 / 2.1 / 2.1 | 1.00 / 0.99 / 1.00 | 1.00 / 0.93 / 1.00 | 1.29 / 1.22 / 1.10 |

The MAP with the true operator scores 1 everywhere (noise-free control).

Reading:
1. **The scores agree with R² on the big ordering.** The fitted skull is best, then the CT formula, then the raw sensor. Fitting the skull lifts the map's SSIM most of all: 0.47–0.56 with the CT formula becomes 0.85–0.92.
2. **Diffusion fails at fine scales within each frame.**
   - Its task map is right down to 2.1–2.3 mm, but each frame only down to 3.2–3.9 mm, no better than the raw sensor's 3.8–4.9 mm. With the CT formula no scale of a single frame agrees (FSC below 0.5 even at 17 mm).
   - Per frame, its power rises about 40-fold from the coarsest scale to the finest relative to the truth (subject 0). This is the texture seen in experiment 12's figure.
   - Its coarse power ratio (0.03) is also low because the calibration's one gain is fitted to the texture-dominated frames.
   - With the true skull, diffusion scores like the truth. The failure comes from operator mismatch, not from the prior.
3. **Smoothing the MAP trades structure for R².** At 3 times the evidence noise level, the fitted MAP's R² rises on every subject (+0.03 to +0.04) and its roughness falls to the truth's. Its map SSIM falls on every subject (−0.03 to −0.10): smoothing removes texture and real local contrast together. So the smoother MAP is not a clean fix for jaggedness.
   - The fitted MAP's frame power ratio crosses above 1 only at the two finest scales (1.3 at 2.1 mm, subject 0): the jaggedness lives there.
4. **11b and 8a differ in structure, not in R².** They have equal R² on subject 0 (0.778 and 0.775), but 11b's map SSIM is 0.72 against 8a's 0.85 and its FSC is 2.4 against 2.1 mm.
5. **FSC at 0.5 is coarse on this grid.** The 17-voxel side has 8 shells, and every good MAP sits at the grid's limit. SSIM and the FSC curves separate what the scalar FSC cannot.

**Experiment 13's samples, scored the same way (Adroit job 3511506, commit 5eb2810; `outputs/structure3d/exp13_seed{0,1,2}.json`).** Fitted operators, subjects 0 / 1 / 2:

| Row | FSC frames, mm | SSIM map | SSIM frames |
|---|---|---|---|
| MAP, fitted | 2.1 / 2.1 / 2.1 | 0.85 / 0.86 / 0.92 | 0.93 / 0.93 / 0.96 |
| diffusion, exp. 12 (Gaussian, 4) | 3.9 / 3.2 / 3.5 | 0.65 / 0.61 / 0.71 | 0.44 / 0.35 / 0.58 |
| 13a (Gaussian, 16) | 3.1 / 2.8 / 2.9 | 0.77 / 0.77 / 0.85 | 0.55 / 0.53 / 0.71 |
| 13b (isotropic, 4) | 3.6 / 3.1 / 3.4 | 0.66 / 0.61 / 0.71 | 0.45 / 0.35 / 0.58 |
| 13c (isotropic, 16) | 3.0 / 2.8 / 2.9 | 0.78 / 0.74 / 0.83 | 0.57 / 0.52 / 0.71 |

The scores agree with 13's verdict.
- **16 samples help structure as they help R².** Single frames become right down to 2.8–3.1 mm instead of 3.2–3.9 mm, and the map's SSIM rises by about 0.13.
- **The isotropic step adds nothing beyond that.**
- **Single frames stay far from the MAP's structure:** SSIM 0.53–0.71 against 0.93–0.96.

### Step 5, experiment 14: the hidden-speed prior without the simulator's hyperparameters (criteria fixed before the runs, 6 Dec 2026)

**Question:** 8a's prior for the hidden speed uses the simulator's own correlation length (3 mm) and `r2` (0.5, which sets the prior's std to the visible speed's std). They are oracles: on a real skull neither is known. Does the fit need them, and can the images choose them?

**Runs:** 8a's recipe on subject 0, with:
- signal-dependent noise;
- 3 ray updates × 30 evaluations;
- the fit on the even-numbered images (`--hold-out`), the odd-numbered held out.

The prior's hyperparameters span a 3 × 3 grid (`scripts/refine_skull_speed3d.py --hidden-correlation --porosity-r2`, new):
- correlation length: 1.5, 3 or 6 mm;
- `r2`: 0.8, 0.5 or 0.2, i.e. the prior's std at 0.5, 1 or 2 times the simulator's.

The centre is the oracle, re-run at this commit. Nine GPU jobs, about 2 h each.

**Data-only choice:** the grid point whose final operator has the highest held-out log evidence of the signal-noise model (`scores.final.held_out.signal_noise.log_evidence`; odd images, never fitted). The truth is used only to score.

**Criteria** (PSF correlation of the final operator, as in 8a):
- **14a, robustness:** the fit does not need the oracle if all nine grid points reach a PSF correlation of 0.90 or more. 0.90 is about the lowest that experiment 9 counted as working (0.895).
- **14b, the verdict:** the images can choose the hyperparameters if the grid point chosen by held-out evidence reaches 0.90 or more, and is within 0.02 of the grid's best PSF correlation. 0.02 is well inside the spread between subjects in experiment 9 (0.895 to 0.942).
  - If 14b passes, the oracle is removed from 8a's recipe on subject 0. A new D entry would then make the choice by held-out evidence part of the recipe, and experiment 9's subjects would follow.

Reported without a threshold: every grid point's PSF correlation, hidden-speed correlation, RMS error and held-out evidence, and whether the choice is the true pair.

### Step 5, experiment 15: does the fitted skull's gain show through the run's noise, when all images are pooled? (criteria fixed before the runs, 6 Dec 2026)

**Why:** with the run's noise every single image reconstructs badly with any operator (R² about 0.01). The task-minus-rest map averaged from the per-image MAPs even ranks the operators wrongly: the CT formula's map correlation is 0.50–0.61, the true operator's 0.34–0.38 (`recon_scores.json` of experiments 9 and 11b). So that reconstruction cannot show what a better skull buys under noise (NEXT-STEPS item 3).

**Pooled reconstruction (D-037):** reconstruct the task response once, from all images (`recon.volume_inverse.change_image`, `change_estimate`).
- **The change image:** the mean task image minus the mean rest image, with each voxel's noise from the images' own spread: `sqrt(var_task/n_task + var_rest/n_rest)`. Data only.
- **Its posterior mean:** whiten by that noise; prior `N(0, s² S)`, with `S` the blood-volume prior's covariance and `s` of maximum evidence on a grid; the operator calibrated by one gain from the data, as before.

**Runs:** `scripts/score_noisy_change3d.py` on subjects 0, 1 and 2, with the run's noisy `skull_das` images.
- **Operators:** the true one, the CT formula's, and the fitted one (8a; experiment 9's on subjects 1 and 2).
- **Rows, per operator:** the per-image MAP's task map (the old way, recomputed here) and the pooled estimate. Plus the change image itself.
- **Scores:** the true task-minus-rest map with `recon.metrics.map_panel` (map and rank correlation, half-maximum Dice, peak and centroid error, roughness) and the FSC resolution.
- **Cost:** CPU only, minutes per subject (one class-partition job).

**Criteria:**
- **15a, pooling helps:** with the true operator, the pooled map correlation exceeds the per-image MAP's by at least 0.10 on every subject. If 15a fails, 15b is not informative and is reported as such.
- **15b, the verdict: the skull gain shows through the noise** if, on at least 2 of the 3 subjects:
  - the fitted operator's pooled map correlation exceeds the CT formula's by at least 0.05;
  - its rank correlation and Dice are not lower by more than 0.02;
  - its centroid error is not worse by more than 1 mm.

  0.05 is below the noise-free gaps between them (0.05 to 0.14).

Reported without a threshold: every row's panel and FSC, the scales chosen and whether they sit at the grid's edge, and how close the pooled fitted map comes to the pooled true one.

**Result (Adroit job 3511541, class partition, commit 5c8a193, 90 s per subject; `outputs/noisy_change/seed{0,1,2}.json`).** Map correlation with the true task-minus-rest map; subjects 0 / 1 / 2:

| Row | Map r | Rank r | Half-max Dice | Centroid, mm | FSC, mm |
|---|---|---|---|---|---|
| change image, unreconstructed | 0.02 / 0.00 / 0.04 | 0.07 / 0.05 / 0.08 | 0.00 / 0.05 / 0.07 | 4.9 / 4.1 / 4.8 | ∞ / ∞ / 15.3 |
| per image MAP, true skull | 0.38 / 0.34 / 0.37 | 0.39 / 0.22 / 0.38 | 0.14 / 0.17 / 0.26 | 3.9 / 3.3 / 3.7 | 11.3 / ∞ / 10.3 |
| per image MAP, CT formula | 0.61 / 0.50 / 0.50 | 0.42 / 0.35 / 0.33 | 0.32 / 0.33 / 0.18 | 2.3 / 2.9 / 3.1 | 2.6 / ∞ / 9.0 |
| per image MAP, fitted | 0.36 / 0.34 / 0.35 | 0.31 / 0.20 / 0.39 | 0.04 / 0.12 / 0.21 | 3.8 / 3.3 / 3.7 | 13.0 / ∞ / 10.5 |
| **pooled, true skull** | 0.76 / 0.75 / 0.70 | 0.57 / 0.56 / 0.47 | 0.25 / 0.44 / 0.09 | 1.1 / 1.6 / 2.1 | 2.5 / 2.3 / 2.8 |
| **pooled, CT formula** | 0.73 / 0.46 / 0.62 | 0.60 / 0.33 / 0.28 | 0.25 / 0.07 / 0.06 | 1.3 / 2.1 / 2.0 | 2.7 / 6.2 / 5.7 |
| **pooled, fitted** | 0.76 / 0.71 / 0.71 | 0.61 / 0.57 / 0.41 | 0.25 / 0.47 / 0.05 | 1.1 / 2.1 / 2.0 | 2.5 / 2.4 / 2.9 |

None of the evidence's noise levels or change scales sits at its grid's edge. The pooled scales are 0.004 to 0.05 of the blood-volume prior's std.

- **15a: passes.** With the true operator, pooling raises the map correlation by 0.37, 0.41 and 0.33 (bar 0.10 on every subject). It also restores the operators' order: under the per-image MAP the true skull was last, and pooled it is level with or above the CT formula everywhere.
- **15b: passes, on 2 of 3 subjects.** Pooled, the fitted operator beats the CT formula:
  - **Subject 1:** by 0.245 in map correlation (rank +0.24, Dice +0.40, centroid equal).
  - **Subject 2:** by 0.080 (rank +0.14, Dice −0.007 within the 0.02 allowed, centroid equal).
  - **Subject 0:** by 0.038, short of 0.05; the CT formula is already strong there (0.73).
  - **So the skull fit's gain shows through the run's noise, once all images are pooled.**
- Reported: the pooled fitted map is as good as the pooled true one on every subject (map r 0.763 / 0.709 / 0.705 against 0.757 / 0.748 / 0.702). Under the run's noise, the remaining error of the fitted skull costs nothing measurable.

**Reading.**
1. Per-image reconstruction was the bottleneck under noise, not the skull. Each image's MAP at its own noise level is mostly prior: averaging 120 of them keeps the prior's shape, and that ranked the operators by how much the prior's shape happens to resemble the response.
2. Pooling first and reconstructing once uses the difference of 60 task and 60 rest images: about 8 times less noise than one image.
3. Half-maximum Dice stays low on subject 2 for every operator (0.05–0.09). The pooled maps are smooth (roughness 0.6–1.3 against the truth's 1.1–1.3), and their half-maximum region is wider than the truth's.
4. The prior for the change is the blood-volume covariance scaled (D-037's assumption). A prior built for responses could sharpen it.

### Step 5, experiment 16: does the skull fit survive data from wave physics? (criteria fixed before the runs, 6 Dec 2026)

**Why:** every fit so far is an inverse crime. The images came from bent-ray operators, the same physics the fit models, so the fit could only work because its model is exact. A real head's echoes come from waves, which the ray model leaves out:
- diffraction, and the first Fresnel zone smoothing the skull;
- reverberation inside the skull;
- multiple arrivals;
- interfaces sharper than the ray model's 0.5 mm grid.

This experiment keeps everything else ideal (CT, hyperparameters, blood prior). It asks only whether the fit still works when the data's physics is not the model's. It is the first of the gaps listed in answer to "could this work on a real person?".

**The full-wave truth (D-038).** Subject 0's true head goes through k-Wave (`fus.backends.fullwave3d`, `scripts/fullwave_greens3d.py`).
- **Grid:** sampled at 0.154 mm (a fifth of the element pitch; 3.1 points per wavelength at the band's top, 3.09 MHz), on a 181 × 181 × 200 grid.
- **Runs:** one simulation per element (1,024) and 4 reference simulations, at CFL 0.3. The k-space reference speed is `C_REF` (E-FUS-039): with k-Wave's default, the skull's 3,444 m/s would put about 2 rad of phase error into the soft tissue at 2 MHz.
- **Green's functions:** `G = G_ref × P_medium / P_ref` at the voxel centres. `G_ref` is the same free-space element function the ray model multiplies, so the two differ only in the skull's transfer function.
- **Operator:** the run's DAS beamformer over these (`scripts/make_fullwave_subject3d.py`; `TabulatedGreens3D`).
- **Images:** by the run's own recipe: same blood volumes, noise floor, effective frames and seed streams. That recipe regenerates the run's ray images to 7e-8, so the images differ from the ray run's through the operator alone.

**What the full-wave truth still shares with the model:**
- **No shear waves:** k-Wave here is a fluid model. Real skull carries shear, and mode conversion at oblique incidence is a remaining gap.
- **The same latent head fields:** the head's porosity and `hidden_c` are generated at 1 mm and interpolated. The finer grid sharpens the interfaces but adds no pore-scale scattering.
- **The same element model in `G_ref`.**
- **The ray run's effective speckle frames:** set from the ray operator (an approximation, expected to matter little).

**The fit:** experiment 8a unchanged (`scripts/refine_skull_speed3d.py --noise signal`, 3 ray updates × 30 evaluations, the simulator's prior hyperparameters), on the full-wave subject.
- It starts from the CT-visible medium on the ray grid, as before.
- Its own forward model is still bent rays.
- The truth it is scored against is the full-wave operator `op_fw`.

**Stage 0, a gate before the 1,024 runs:** the reference and elements 0, 31, 495 and 1023 (two corners, the centre, the far corner) on an Adroit GPU, and E-FUS-038 and E-FUS-039 on Adroit.
- **Stop** and report if any recording is not finite, a tail level is above −40 dB (`KWaveConfig.max_tail_level_db`), or the time per element is more than twice the estimate (125 s on an A100).
- **Reported, no threshold:** the agreement of the full-wave and true ray Green's functions of those elements at the voxels (amplitude-weighted RMS phase difference, magnitude ratio). That mismatch is what the experiment measures, not a defect.

**Scores:** PSF correlation with `op_fw` (`recon.metrics.operator_agreement`) of three operators:
- `c_start`: the CT-visible start (`op_start`);
- `c_fit`: the fitted medium re-traced (`op_final`);
- `c_ray`: the true skull through bent rays (`op_skull_das_ray`), the ceiling the ray model can reach.

**Criteria:**
- **16a, the fit closes the gap:** `c_fit − c_start ≥ 0.5 (c_ray − c_start)`. On its own data 8a closed 89 % of the gap (0.468 → 0.942 of 1).
  - If `c_ray − c_start < 0.10`, the ray model is the limit, not the fit, and 16a is reported as not informative.
- **16b, the hidden speed is right:** the fitted `hidden_c` correlates with the true one inside the skull at ≥ 0.5 (8a on its own data: 0.83).
- **16c, the reconstruction gains:** in the noise-free control on the full-wave images (`scripts/score_structure3d.py`), the fitted operator's MAP R² beats the CT formula's by ≥ 0.05, with no D-034 column clearly worse. On ray data the gap was 0.18 (0.775 against 0.595).

All three thresholds were set from the ray-data results before any full-wave number existed. Each leaves room for degradation while still calling a clear gain a gain.

**Reported without a threshold:**
- `c_ray` itself: how well the ray model describes wave data.
- The fit's evidence for its own result against the true ray operator's.
- The R² of the MAP with the true ray operator (the ray ceiling in reconstruction).
- The pooled noisy-change rows of experiment 15 (`scripts/score_noisy_change3d.py`).
- The D-036 structure scores.
- The stage-0 diagnostics.

**Reading:**
- **16a–16c pass:** the fit transfers to wave data; the inverse crime is not what made it work.
- **16a fails while `c_ray` is high:** the fit breaks on unmodelled physics, for example the evidence pulled by reverberation.
- **`c_ray` low:** the bent-ray model is not accurate enough for this skull and probe, whatever the fit does. The next step is a better forward model, such as full-wave in the loop or a learned correction.

**Cost:**
- **Element runs:** about 36 A100-hours (125 s × 1,024, from E-FUS-031's measured 2.3 ns per point-step), as 32 jobs of 32 elements. The A40s and MIG slices are slower. GPU memory about 3.5 GB per run (15.1 M padded points, float32); a 71 MB recording per run.
- **Outputs:** 4 GB of element spectra on scratch. The assembly needs about 12 GB of RAM (CPU, minutes). The operator build, the fit (as 8a, about 3 GPU-hours) and the scoring (CPU) come after.

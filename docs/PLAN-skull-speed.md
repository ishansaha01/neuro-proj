# Plan: a better skull sound-speed map for CT-guided reconstruction

Status: proposed, 3 Dec 2026. Follows ROADMAP D-033 and D-034 and the diagnosis in the change-log entry "Metric panel and diffusion by projection". Each step ends with a go/no-go gate, and the next step only starts if the gate passes.

**Update, 3 Dec 2026: step 1 is done and its gate says stop CT-only work** (PSF correlation 0.47, below 0.6). Steps 2 to 4 are skipped; the next step is step 5. A first look at step 2, started before the step-1 result came in, agrees. Results in section 7.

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

### Next

Step 5: estimate the speed map, `hidden_c` included, from the ultrasound data, starting from the CT's geometry. The decision is the user's (section 5); nothing is started.

### Step 5, experiment 2: can the data guide a refinement? (criterion fixed before the run, 3 Dec 2026)

Operators along a path from the CT-visible skull to the true one (`scripts/hidden_path3d.py`): `alpha_a` (a × the true `hidden_c`, a = 0, 0.25, 0.5, 0.75, 0.9, 1, 1.1, 1.25) and `sigma_s` (`hidden_c` smoothed by s = 1, 2, 3 mm). Each is scored by the evidence of the subject's images under it (`scripts/score_operators3d.py`), on the noise-free and on the noisy images; all scores from one run on one machine.

**The data can guide a local refinement** if, on the **noisy** images:
1. the evidence rises monotonically along a = 0, 0.25, 0.5, 0.75, 0.9, 1;
2. a = 1 beats a = 1.1 and a = 1.25 (the evidence peaks at the truth, not beyond it);
3. it orders the smoothed maps as the operator does: 1 mm > 2 mm > 3 mm > CT-visible.

If 1 fails between a = 0.5 and 1 on the noisy images, the noise hides the fine structure the operator needs (the blur experiment: about 1 mm), and refinement from these data is not worth building.

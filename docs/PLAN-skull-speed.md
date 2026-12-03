# Plan: a better skull sound-speed map for CT-guided reconstruction

Status: proposed, 3 Dec 2026. Follows ROADMAP D-033 and D-034 and the diagnosis in the change-log entry "Metric panel and diffusion by projection". Nothing here is built yet. Each step ends with a go/no-go gate, and the next step only starts if the gate passes.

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

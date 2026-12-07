# Skull-aware transcranial fUS: a one-page summary

As of 2026-12-06 (commit after 9b755d0). Every number below is from simulation; each row names the experiment in [PLAN-skull-speed.md](PLAN-skull-speed.md) that produced it.

## Abstract

Ultrasound can image brain blood volume through the skull, but the skull distorts the image, and CT alone cannot say how. We built a deterministic, physics-grounded simulator of a 3D head, a functional ultrasound (fUS) probe and a CT scanner, with 86 registered evals checked against outside references (72 passing, 14 failing and reported; [evals/REGISTRY.md](../evals/REGISTRY.md)). In it, a CT-only skull model recovers a point-spread-function (PSF) correlation of only 0.47. Fitting the skull's X-ray-invisible sound speed from the noisy ultrasound images themselves raises this to 0.94 and the blood-volume map R² from 0.60 to 0.78. On three simulated subjects the fitted skull beats the CT formula every time.

## Problem and approach

Skull sound speed depends on porosity, which CT sees, and on microstructure, which it does not. We model the speed as c = c_CT + mask × c_hidden, so the hidden part must come from ultrasound.

1. **Simulate.** Eikonal bent rays through the skull give each voxel's delays; a power Doppler operator H = |A|² maps blood volume to images with speckle noise.
2. **Fit the skull.** Write c_hidden as filtered white noise z. Maximise the Gaussian evidence of the noisy images over z and the noise parameters with L-BFGS, re-tracing rays between three rounds.
3. **Reconstruct.** Use the fitted operator for a MAP blood-volume estimate, scored against the true skull's operator and the CT formula's.

## Highlight results

The fitted skull recovers most of what CT misses, on every subject tested.

| Result | CT only | Fitted from ultrasound | True skull | Source |
| --- | --- | --- | --- | --- |
| PSF correlation, subjects 0 / 1 / 2 | 0.47 / 0.73 / 0.49 (CT-visible start) | 0.94 / 0.90 / 0.94 | 1 | Experiments 8a, 9 |
| Hidden-speed correlation, subject 0 | – | 0.83 | 1 | Experiment 8a |
| MAP blood-volume R², noise-free, subjects 0 / 1 / 2 | 0.60 / 0.77 / 0.64 (CT formula) | 0.78 / 0.86 / 0.85 | 1 | Experiments 8a, 9 |
| Pooled noisy reconstruction, map r, subjects 0 / 1 / 2 | 0.73 / 0.46 / 0.62 | 0.76 / 0.71 / 0.71 | 0.76 / 0.75 / 0.70 | Experiment 15 |

- Swapping the true speed alone into a CT skull lifts PSF correlation from 0.42 to 0.98: the speed is the dominant error (step 0 of the plan).
- Pooling noisy frames roughly doubles map correlation over single images (0.76 vs 0.38 with the true skull; experiment 15).
- A diffusion prior (experiments 12–13) stayed about 0.40 R² below MAP and resolved only 3.2–3.9 mm against MAP's 2.1 mm (D-036), so MAP is kept.

## Comparison with established approaches

Ours keeps CT as a prior and learns only the part of the speed CT cannot see, from the fUS data, with no contrast agent. The established approaches have experimental evidence; ours has simulation only. Only A1 has been run in our simulator; A2 and A3 are compared on what their papers report.

| | A1. CT-based model | A2. Microbubble guide stars | A3. Echo-mode sound-speed estimation | B. Ours: CT prior + fitted hidden speed |
| --- | --- | --- | --- | --- |
| Main idea | CT → porosity → sound speed, then simulate the delays | Echoes from injected microbubbles act as point sources that measure the delays | Sound-speed map from phase shifts or focus quality of ordinary echoes (CUTE, reflection matrix) | CT speed map plus a hidden part fitted from power Doppler speckle statistics |
| Information used | CT | Bubble echoes | Tissue echoes | CT and the fUS frames |
| Blind spot | Microstructure: speed depends on pore size as well as porosity, beyond clinical CT [1] | Regions without isolated bubbles | Strong skull aberration; CUTE is biased toward its starting model [2] | What the forward model leaves out (shear, scattering) |
| Needs | CT and a solver | Contrast injection; human work so far through the thin temporal window [3] | The probe only | CT and the fUS frames; about 2 GPU-hours per subject |
| Evidence so far | Ex vivo and clinical focusing; full-wave versions exist [4] | In vivo human vascular imaging [5] | Phantoms and soft tissue [6] | Simulation, with the same ray model making and fitting the data |
| In our simulator, subject 0 | PSF 0.47, R² 0.60 | not built | not built | PSF 0.94, R² 0.78 |

Three literature searches found no method combining a CT prior with a residual fitted from fUS speckle; that is not yet a full review.

## Limits

Every result so far is in simulation, and the fit uses the same ray model that made the data.

- **Inverse crime:** data and fit share the ray physics; experiment 16 breaks this with full-wave data.
- **Idealised CT:** the simulated CT is cleaner than a clinical scan.
- **Oracle hyperparameters:** prior length and RMS are set from the truth; experiment 14 tests mismatched values.
- **Simulated blood prior;** no shear waves or pore-scale scattering; no hardware or real-subject data.

## Next steps

The next result that matters is whether the fit survives data it did not generate.

1. **Experiment 16, full-wave test (first-stage check queued).** Replace the ray-made data with k-Wave simulations (about 36 A100-hours) and refit. It passes if the fit closes at least half the gap to the ray answer, keeps hidden-speed correlation ≥ 0.5, and still beats CT by ≥ 0.05 R² (D-038).
2. **Experiment 14, hyperparameter robustness (1 of 9 fits done).** Nine fits with the prior's length and RMS set wrong.
3. **Realistic CT and priors.** Add clinical CT artefacts and a blood-volume prior learned from real fUS.
4. **Real data.** Test on ex vivo skull and phantom recordings, then in vivo.

## References

1. Clinard et al. 2025, *The speed of sound in skull-mimicking digital phantoms depends on the microstructure*. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12612803/
2. *Probing the speckle to estimate the effective speed of sound*, arXiv 2505.07566. https://arxiv.org/pdf/2505.07566
3. *Automatic aberration correction for transcranial functional and super-resolution ultrasound imaging in rodents and nonhuman primates*, arXiv 2605.01538. https://arxiv.org/pdf/2605.01538
4. Almquist et al., *Rapid full-wave phase aberration correction method for transcranial high-intensity focused ultrasound therapies*. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5143441/
5. *Super resolution imaging through the human skull*, arXiv 1811.10653. https://arxiv.org/pdf/1811.10653
6. *Iterative pulse–echo tomography for ultrasonic image correction*, Sensors 2024. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10975985/

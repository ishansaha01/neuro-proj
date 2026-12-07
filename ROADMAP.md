# Roadmap

This file is the project's working plan and its record of every change. It has three parts:

1. **[Milestones](#1-milestones)**: what we are building, phase by phase, with checkboxes.
2. **[Design decisions](#2-design-decisions)**: numbered decisions (D-xxx), each with its reason and status. Change a decision by adding a new entry that supersedes the old one, not by editing history.
3. **[Change log](#3-change-log)**: one entry per change to the repo, newest first: what changed, why, and which files.

**Rules for every change**
- Each change gets a change-log entry here in the same commit.
- Each simulation output must be reproducible from `(config file, seed, code version)` alone.
- Each physical constant in the code names its source (paper, table, or "assumed, to verify").
- No hidden randomness: every random draw goes through the seed tree (D-004).

---

## 1. Milestones

**Wednesday goal (18 Nov 2026):** a complete synthetic simulation with a 3D ground-truth head, a fUS sensor model and a CT scanner model, all driven by one config and one seed, ready to produce data.

### Phase 0 — Project setup *(Mon 16 Nov)*
- [x] Repo created and cloned; proposal page 1 added
- [x] README.md and ROADMAP.md
- [ ] Python toolchain: this Mac only has system Python 3.9. Install `uv` and pin Python 3.11+ (needs your OK, since it downloads an installer)
- [x] `pyproject.toml` with pinned dependencies: numpy, scipy, pyyaml, h5py or zarr, matplotlib, k-wave-python, scikit-image; optional jax and jwave
- [x] Package skeleton `src/neurosim/` with `common/` (seed tree, units, config schema, I/O)
- [x] Determinism test: same config and seed give byte-identical outputs

### Phase 1 — Ground-truth head *(Tue 17 Nov)*
Output: one HDF5/Zarr file per head holding 3D voxel maps on a common grid (default 0.5 mm isotropic), plus the config that made it.

- [x] **Anatomy (procedural):** nested ellipsoids for scalp, skull, CSF and brain. Smooth random deformation (Gaussian random field) of each surface, so every seed gives a different head shape. Skull thickness map with realistic regional variation, thinner at the temporal window.
- [x] **Skull microstructure:** three-layer skull (outer table, diploë, inner table). Porosity field φ(x) that is low in the tables and high in the diploë, with spatially correlated random texture.
- [x] **Material mapping:** derive every physical property from the microstructure (D-002):
  - acoustic: sound speed c, density ρ, attenuation α (porosity mixing law, Aubry et al., 2003);
  - X-ray: volume fractions of soft tissue, water and bone mineral → μ(E) (used in Phase 3).
  - Hidden variation: add a component of sound speed that the CT cannot see, tuned so CT explains about 23–53% of sound-speed variance (Webb et al., 2018). This is what makes the CT an *imperfect* prior.
- [x] **CBV ground truth:** baseline vascular density map (higher in grey matter); a target region (default: a cortical patch, analogous to the parietal/motor areas decoded in Norman et al., 2021); task design → hemodynamic response function → ΔCBV(t) time series in the target. Blood speed field for the Doppler model.
- [ ] **Real-data skull path (optional):** load skull geometry from MUG500+ (meshes and segmentations) or HU volumes from CQ500, so procedural and real skulls share one interface.
- [ ] **Generative skull path (stretch):** SkullGAN (Naftchi-Ardebili et al., 2023) generates 2D skull CT slices; check whether weights are public and whether it can feed 2D imaging planes.
- [x] Sanity checks: layer thicknesses, property ranges and CT-vs-sound-speed R² checked against literature values; orthogonal-slice figures.

### Phase 2 — fUS sensor model *(Tue 17 – Wed 18 Nov)*
Output: per run, raw channel data (RF), beamformed IQ frames, a power Doppler image series, and the matching no-skull run.

- [x] **Imaging plane:** take a 2D plane through the 3D head under the probe (D-003). The probe position and angle are config parameters.
- [x] **Transducer:** 128-element linear array; centre frequency 2 MHz (sweep 1–3 MHz); pitch and element width set from wavelength; Gaussian-modulated pulse with set bandwidth; element directivity.
- [x] **Transmit sequence:** 7–11 plane waves over ±10°, coherent compounding; PRF and compounded frame rate set by imaging depth; Doppler ensemble length (e.g. a few hundred compounded frames per CBV image).
- [x] **Scatterers:** static tissue scatterers (speckle) plus moving blood scatterers whose number density follows CBV and which move with the blood speed field. Blood is a weak scatterer compared with tissue.
- [x] **Acoustic solver:** k-wave-python, pseudo-spectral, with heterogeneous c, ρ and power-law absorption (D-001). The same medium without the skull gives the paired clean run.
- [x] **Electronic noise:** additive, seeded, set by an SNR parameter.
- [x] **Processing chain:** delay-and-sum beamforming (assuming the brain's speed of sound, as a real scanner does), compounding, SVD clutter filter (Demené et al., 2015), power Doppler → CBV image.
- [ ] **Noise ablation switches:** each skull effect on or off on its own, for example a homogeneous skull with the same mean properties (no aberration), zero bone absorption (no attenuation), matched impedance (no reverberation).
  - *Built. Attenuation and reverberation switches have passing evals (E-DATA-006, E-FUS-006); the aberration switch does not (E-DATA-007 failing: homogenising the skull removes heterogeneity but not thickness-driven aberration).*
- [x] **Fast path (from the proposal):** precompute the skull operator once per element and angle, then synthesize the echoes for any blood configuration linearly (Born approximation). Check against the full simulation on a small case. Estimate memory before building.
- [x] Sanity checks: point-spread function in water against theory; arrival-time shifts through a homogeneous slab against analytic values; attenuation against α·f·d; activation recovered in the no-skull case.

### Phase 3 — CT scanner model *(Tue 17 – Wed 18 Nov)*
Output: simulated CT volume in HU from the same head, plus the scan settings used.

- [x] **Source:** polyenergetic spectrum for a given kVp and filtration (SpekPy), default 120 kVp.
- [x] **Attenuation:** μ(E) per voxel from material fractions and mass-attenuation tables (NIST XCOM) for soft tissue, water and cortical bone.
- [x] **Projection:** fan-beam geometry per slice to start (3D cone beam later), ray-driven line integrals, polyenergetic Beer–Lambert, so beam hardening appears without extra modelling.
- [x] **Detector:** Poisson photon noise for a given tube current (mAs) and detector size; optional electronic noise.
- [x] **Reconstruction:** filtered back-projection with a choice of kernels (ramp, Shepp–Logan, Hann); calibration to HU with water and air.
- [x] **HU → acoustics:** the clinical linear HU-to-density/sound-speed map (Marquet et al., 2009), with constants randomized within published error bounds (Webb et al., 2018). This is the CT prior the reconstruction will use.
- [x] Sanity checks: water ≈ 0 HU and air ≈ −1000 HU; cortical bone HU in the published range; HU shifts with kVp and kernel in the direction Webb et al. report; R² of CT-derived vs true sound speed in the 23–53% band.

### Phase 4 — Dataset generation *(after Wednesday)*
- [x] Sweep driver: grid or random sweeps over skull seed, frequency, probe pose, target region and noise switches.
- [ ] Paired dataset format: clean CBV, corrupted CBV, raw channel data, CT volume, ground-truth skull, and task labels per frame.
  - *Built except raw channel data, which exist only as spectra inside the scatterer fidelity and are not stored. Statistical-fidelity speckle is too optimistic (E-FUS-022 failing, D-018).*
- [ ] Brain activity from real task recordings (Rabut et al., 2024; Caltech primate data) instead of the synthetic HRF, so every frame carries a real label.

### Phase 5 — Reconstruction and evaluation *(after Wednesday)*
- [x] Baselines: no skull (upper bound); delay-and-sum with SVD filtering; CT-derived delay correction; true-skull correction.
- [ ] Diffusion prior on clean CBV images.
  - *Built and trained at CPU scale; E-RECON-001 failing (weak at high noise).*
- [ ] Known-skull DPS, then uncertain-skull BlindDPS, then raw-channel guidance (stretch).
  - *Known-skull DPS and a per-scene screen calibration are built. The uncertain-skull case does not work yet (E-RECON-008 failing; phase-screen model mismatch). Raw-channel guidance is not built.*
- [x] Metrics: decoding accuracy, activation-map overlap, CBV correlation, contrast, uncertainty calibration, runtime.
- [ ] Robustness: elastic solver with shear waves, perturbed HU maps, a different solver; then real transcranial data.

### Phase 6 — 3D ultrasound physics *(from 25 Nov; plan approved 25 Nov, decision D-024)*
Simulator only; 3D reconstruction is the next phase. The 2D pipeline and reconstruction keep working unchanged.
- [x] Docs: D-024, `docs/ARCHITECTURE.md` contracts for 3D.
- [x] Core geometry: `ProbeFrame`, `sample_frame`, `VolumeMedium`, `MatrixTransducer` (32 x 32), 2-tilt plane waves, 3D reference Green's function.
- [x] 3D eikonal solver; timing gate (measured s per node per element on the M5 Pro, projected demo cost, user confirms the size if over target). *Done 25 Nov: numba kernel (D-025); E-FUS-026 and E-FUS-028 pass, E-FUS-027 fails (see the change log).*
- [x] 3D ray integrals (travel time, absorption, 3D interface transmission, point-source spreading in layers) and the ray-parameter bank. *Done 26 Nov: `bent_ray3d.py`; spreading per D-026, not the transport equation; E-FUS-029 and E-FUS-030 pass, E-FUS-036 fails, E-FUS-031 passes (built 2 Dec on an Adroit GPU; see the change log).*
- [ ] 3D imaging chain: synthesis, beamforming with a 2D aperture, sparse PSF operator, 3D speckle and resolution, both fidelities. *Mostly done 26 Nov: synthesis, beamforming, sparse operator, 3D resolution and speckle, statistical tier; E-FUS-035 passes, E-FUS-033 and E-FUS-034 fail. Open: the scatterer tier's frame loop in 3D (moving blood, tissue, motion, noise, SVD filter), the 3D electronic noise level, and the support of the sparse operator (next steps).*
- [ ] 3D scene, 3D CT prior, probe pose with two tilts, bundle I/O, `configs/run_demo3d.yaml` and `run_small3d.yaml`.
- [ ] 3D viewer (volume slices, maximum-intensity projection over time, probe footprint on the head).
- [ ] Demo run from seed 0 and comparison with the 2D run of the same pose.
- [x] **CT-predicted 3D operator too dim (D-034):** explained 3 Dec (change log). The 20 dB is the CT prior's Aubry 2003 absorption law (D-014(c)), not a conversion bug; with the truth's law the mean level agrees to 0.4 dB (E-DATA-014). Left over: with the true absorption the CT skull is too transparent (+11.5 dB focusing, mostly the X-ray-invisible sound speed; +6.4 dB interfaces), and the operator's shape is wrong whatever the absorption (relative error 0.96).
- [ ] **Absorption law of the CT prior (user's choice):** keep Aubry 2003 (deliberately mismatched, calibrated by `operator_gain`), switch to the truth-consistent law, or sample the law across a range. Undecided; D-014(c) stands until a new D-entry.
- [ ] **CT-guided reconstruction on all 8 subjects (D-033, D-034):** export the operators of seeds 1 to 7 (Adroit) and report the panel per method across subjects.
- Evals planned: E-FUS-026 to E-FUS-035, E-DATA-012, E-DATA-013 (claims in the change-log entry of 25 Nov). E-FUS-032 was merged into E-FUS-029 and E-FUS-036 added (change log, 26 Nov).

**Next steps (paused 26 Nov, after step 5, in order):**
1. **E-FUS-036 decision (needs the user).** The traced 3D travel time below the 15-degree tilted slab is off by up to 0.085 period at 2 MHz (rms 0.048) on the 0.25 mm grid, against the lambda/14 budget; 0.15 at 0.5 mm. The error is in the voxelised medium, not in the ray: the traced times are *shorter* than the exact first arrival, which no path through the exact slab can be, and the exact Fermat path integrated through the voxelised slowness already scatters by +-0.09 period. At 0.125 mm the four pairs checked fall to at most 0.048. Options: (a) represent tilted faces with partial-volume voxels (the head volumes are resampled, not binary, so this may also be what production sees; to check on the default head), (b) a 0.125 mm acoustic grid (8 times the nodes and eikonal time), (c) accept and record the bound. E-FUS-027 stays failing as before (its numbers are the grid values of the same staircase).
2. **E-FUS-031: done 2 Dec, passing on an Adroit GPU (0.60 dB against 2 dB; change log).** Kept for the record: 3D k-Wave on a small low-frequency slab is the only check of 3D amplitudes that does not share the ray model's approximations. Measured: the pure-Python k-Wave costs about 0.2 s per step on a 2.0e6-point padded 3D grid (0.3 mm, 67 x 67 x 79 nodes plus the default 20-point layer). With reciprocity (source at each target, sensors on the array plane; one slab run and one homogeneous reference run per target), 2 targets and about 1 700 steps at CFL 0.3 give 4 runs of about 6 min, about 25 min in all; about 10 min with a 10-point absorbing layer. ARCHITECTURE section 8 budgets a few minutes per eval. `fullwave_solver.simulate` and `pml_sizes` already accept 3D grids.
3. **E-FUS-034: the support of the sparse operator (needs a decision).** The default box (4 mm laterally and in elevation, 2 mm axially) keeps only 87 % of a point image's energy in water and 83 % through the slab with correction, against the 1 % budget; the far sidelobes of the boxcar 25 mm aperture spread further. Through the slab *without* correction it keeps 1.7 %: the whole image is displaced by 3.5 mm, so a box centred on the scatterer cannot represent uncorrected beamforming. Options: a box centred on the model-vs-true delay shift for each pixel, a larger box (cost grows with its volume), a Hann receive window (lower sidelobes, wider main lobe), or a different budget. Threshold unchanged.
4. **E-FUS-033: the reference of the 3D PSF eval (needs a decision).** The simulated transverse widths at 30 mm (f-number 1.2) are 13 % (single plane wave) and 11.5 % (compounded) above the paraxial theory, against a 10 % budget; axial is -1.9 %. Diagnosis, not part of the eval: the single-plane-wave error falls with depth, 7.3 % at f-number 1.8 and 4.8 % at 2.4, as the paraxial `D / z` approaches the true sine-space aperture (8 % narrower at 1.2) and the 1/r and element-directivity tapers weaken; the compounded and axial errors at 60 mm (10 %, 6 %) come from the finite transmitted beam, which the theory takes as an infinite plane wave. The chain itself passes the unit checks (unit gain at the pixel; operator equal to synthesis plus beamforming to 3e-7). Options: a non-paraxial reference (sine-space aperture with the 1/r and directivity tapers), or the paraxial reference at f-number 1.6 as in E-FUS-010. Kept failing as written.
5. **Number of frequencies in 3D.** D-024's provisional "about 48 frequencies" is too low: the time-window check (`fus.window`) needs at least 81 for a 26 x 26 x 14 mm ROI with the full matrix, and the 24 x 24 x 30 mm demo volume will need more (the 2D demo uses 136). To be fixed with the step 6 configs.
6. **Cost of the 3D operators.** E-FUS-034 (three cases, 8 125 pixels, 96 frequencies) took 42 min while another job shared the cores, and a 5 733-pixel image about 3 min per case after the beamformer's frequency chunks were enlarged. Projected for a demo operator (17 280 pixels, CBV cells refined 2 x 2 x 2, about 120 frequencies): tens of minutes each, so a scene with four operators would exceed the 1 h target of D-024. Measure before step 6, then reduce (fewer frequencies by gating, no refinement, a smaller support, or caching the reference Green's function per pixel).
7. **Production batch size.** At the default `max_batch_bytes` (256 MiB) the demo grid (5.2e6 nodes) solves 3 elements per batch, so 3 of 15 threads work: about 2 h of eikonal instead of about 24 min. The 3D configs (step 6) need about 1.3 GiB (16 elements).
8. **Rest of step 5:** the scatterer tier's frame loop in 3D (`acquire_frames` with moving blood, tissue, rigid motion, electronic noise and the SVD filter), and the electronic noise level referred to the nominal blood echo of a volume (`fus.noise`). A 3D speckle-variance eval (the analogue of E-FUS-022) is not planned yet.
9. **Step 6: 3D scene, 3D CT prior, pipeline and configs.**
10. **Step 7: 3D viewer; step 8: demo run and write-up.** A first static preview of the 3D chain is `results/figures/preview_3d_point_targets.png` (`scripts/plot_3d_preview.py`).
11. **Full eval run on one machine,** then `scripts/build_registry.py`. Regenerating the registry from a machine that has run only the new evals marks every other eval "not built", so `evals/REGISTRY.md` is still unchanged (E-FUS-026 to E-FUS-030 and E-FUS-033 to E-FUS-036 are not in it yet).
12. **Open from the 2D viewer:** the CT-corrected column of the local demo run differs from `results/figures/demo_run_seed0.png` (its brightest pixel); not yet explained.

### Open items *(as of the evening of 17 Nov, after the fixes to speckle, refraction and the skull model)*

Next steps, most important first:
1. **Make the functional signal measurable.** With realistic speckle (D-022) decoding is at chance for every method, including the no-skull image, and activation maps correlate 0.1 to 0.2 with the truth. Nothing about reconstruction quality for *function* can be concluded until this is fixed: longer or more ensembles per image, more blocks, a design regressor with the HRF in the contract, a decoder restricted to a region, and a check of whether the head model's blood speeds (median 0.75 mm/s in plane) and the single velocity per resolution cell are realistic. At 2 MHz, 1 mm/s is a Doppler shift of about 2.6 Hz, inside the clutter band: whether microvascular blood survives the clutter filter at all is a question for the scatterer tier.
2. **Replace the brightness criterion by a normalised coherence criterion** (coherent power over sub-aperture incoherent power at the same pixel), then re-run E-RECON-013 and E-RECON-014 unchanged. Until they pass, the calibration is not safe to use unattended.
3. **Find the CT amplitude error.** Bent-ray amplitudes through the CT-derived medium predict a sensitivity that is wrong by more than a decade over the brain, so the skull model is used for delays only (D-023). True delays alone give 0.72 to 0.79; true delays and amplitudes 0.79 to 0.91.
4. **Richer skull family.** The best fit of the present family leaves 71 ns rms of travel-time error (depth structure and ray-path change); scenes with nominal errors near half a period (6 and 7) need multi-start.
5. **Noise level (D-017).** Tie `electronic_snr_db` to a measured transcranial sensitivity.
6. **Confirm the choices in D-011, D-014 and D-023.**
7. **Scatterer tier.** Default scatterer density is 4 to 6 per resolution cell (proposed `n_blood` = 24000), and re-entrant blood paths stop speckle renewing for lateral flow; both need fixing before the scatterer tier is used as a reference for anything but the mean.
8. **Evals to strengthen** (from the independent review): replace the self-comparing evals listed in the "Fixes from an independent review" entry; check k-Wave absorption at y = 1.1 and 1 to 3 MHz; compare `bent_ray` with k-Wave on a textured skull; add an absolute CT noise-level eval; run E-DATA-001 on more seeds (CT R^2 falls below the band on some demo scenes).
9. **Not built:** real-skull paths (MUG500+, CQ500, SkullGAN), real task recordings, cone-beam CT, raw channel data in the bundles, the elastic (shear-wave) robustness test, j-Wave.
10. **Values marked `assumed, to verify`** are listed in each package's change-log entry and in the config field docs; each needs a source or a decision.

---

## 2. Design decisions

**D-001 — Acoustic solver: k-wave-python first, j-Wave as an option.** *Proposed, 16 Nov.*
The proposal names k-Wave, the standard for transcranial simulation, and k-wave-python ships a C++ OpenMP binary for Apple Silicon. j-Wave is a JAX port of k-Wave and is differentiable, which will matter later when the reconstruction needs gradients through the physics (raw-channel guidance). The solver sits behind one interface so we can switch.

**D-002 — One latent microstructure drives both CT and acoustics.** *Proposed, 16 Nov.*
If we set sound speed straight from HU, the CT would be a perfect prior and the main result would be meaningless. Instead, the ground truth is porosity plus composition, and both the X-ray attenuation and the acoustic properties are computed from it. A hidden component of sound speed is added that X-rays cannot see, tuned so CT explains 23–53% of sound-speed variance (Webb et al., 2018). The CT model then has to recover the skull through a realistic, imperfect measurement.

**D-003 — Anatomy in 3D, ultrasound in 2D planes.** *Proposed, 16 Nov.*
At 2 MHz a full-wave grid needs about 6 points per wavelength at the top of the band, roughly 0.08 mm spacing. A full 3D head at that spacing has on the order of 10⁹ voxels, which is not practical on a laptop (Apple M5 Pro, 24 GB). A 2D plane through the head, about 100 mm deep by 60 mm wide, is about 10⁶ grid points, which runs in seconds to minutes. A linear array also images a single plane, which is how real fUS works, and the proposal's simulation is 2D. The head stays 3D so that probe placement, out-of-plane skull shape and the CT are all real 3D objects. 3D acoustic runs on small cropped volumes are a later option.

**D-004 — Determinism through a seed tree.** *Proposed, 16 Nov.*
One root seed per run, split with `numpy.random.SeedSequence.spawn` into named streams: `anatomy`, `skull_microstructure`, `hidden_soundspeed`, `cbv`, `tissue_scatterers`, `blood_scatterers`, `us_electronic_noise`, `ct_photon_noise`. Changing one stream, for example the ultrasound noise, leaves every other part of the run bit-identical. Every output stores its config, its seed and the git commit.

**D-005 — Every noise effect is a switch.** *Proposed, 16 Nov.*
Aberration, attenuation, reverberation, tissue clutter, electronic noise and CT photon noise can each be turned on or off and scaled from the config. This allows clean ablations: how much of the image loss comes from each effect.

**D-006 — Three-tier forward model through a Green's bank.** *Proposed, 17 Nov.*
Everything a medium does to the sound field is stored once per skull as `B = G_medium / G_ref`, the one-way transfer function from each array element to each ROI point relative to a homogeneous reference at 1540 m/s. Three backends produce it behind one interface: `analytic` (water), `ray` (straight rays: delay, absorption, interface loss; seconds) and `kwave` (full wave; one simulation per element). This is the proposal's speed-up made concrete: the skull is simulated once, and any blood configuration is then synthesised linearly. Details in `docs/ARCHITECTURE.md` section 5.

**D-007 — Born approximation for blood and brain tissue; two data fidelities.** *Proposed, 17 Nov.*
Blood and brain-tissue scatterers are weak, so received signals are linear in them while the skull is treated exactly through the bank. `scatterer` fidelity moves explicit scatterers frame by frame (slow, physically explicit). `statistical` fidelity uses the fact that for random-phase blood the expected power Doppler image is linear in CBV, `E[PD] = H @ cbv` with `H = |A|^2`, plus gamma speckle and a noise floor (fast). E-FUS-014 checks the second against the first. `H` is also the image-domain forward model of the reconstruction.

**D-008 — Full-wave solver: k-wave-python 0.6.2, pure-Python backend, dispersion off, CFL 0.1.** *Proposed, 17 Nov. Supersedes the solver-binary part of D-001.*
k-wave-python 0.6.2 ships a NumPy solver, so no C++ binary is needed and the same code runs on Windows, macOS and Linux. Its dispersion term is switched off by default: with bone-like absorption at y = 1.1 it raises the simulated phase speed about 21 % above the sound-speed map, so the reference tier would not simulate the medium the head model describes (E-FUS-003, E-FUS-008). Default CFL is 0.1 because the k-space scheme has a phase error next to bone that grows with CFL^2. j-Wave is not wired in yet. Cost: about 300 core-hours for 128 elements at full resolution, so the `ray` backend is the workhorse and k-Wave is a small-scale reference.

**D-009 — PyTorch for the diffusion prior and the reconstruction.** *Decided by Sanketh, 17 Nov.*
Familiar, installs easily on Windows and macOS, runs on CPU. JAX (which would pair with j-Wave) was the alternative.

**D-010 — The paired clean run removes the skull in place.** *Proposed, 17 Nov.*
"Without the skull" means the same imaging plane with skull pixels given grey-matter acoustic properties (`head.ablations.remove_skull`). Geometry, scalp, CSF and brain are unchanged, so the clean and corrupted images are registered pixel for pixel.

**D-011 — Corrected beamforming is phase conjugation against a model bank.** *Proposed, 17 Nov.*
`das` takes a model `GreensBank`. The homogeneous bank gives conventional delay-and-sum at 1540 m/s. A ray bank through the CT-derived skull gives the "CT-derived delay correction" baseline; a ray bank through the true skull gives the "true-skull correction" baseline. The beamformer is normalised to unit scatterer gain under its model, so a correct model restores the peak by construction and pays in noise gain where the model field is weak. A plain average was the alternative; it leaves the corrected peak 1–3 dB low because phase conjugation cannot restore the transmit amplitude an aberrator removes. To confirm.

**D-012 — One global absorption exponent, y = 1.1.** *Proposed, 17 Nov.*
k-Wave's power-law absorption needs one exponent for the whole medium and is singular at y = 1. Absorption is stored as `alpha0` in dB/(cm MHz^y).

**D-013 — Blood scatterer model.** *Proposed, 17 Nov.*
Constant-magnitude scatterers with random signs (all-positive amplitudes make the mean density a coherent reflector), density proportional to CBV, moving on re-entrant straight paths so the density stays proportional to CBV, normalised so that `E[PD] = H @ (cbv * cell_area)` whatever the scatterer count.

**D-014 — Material constants: choices that need the team's confirmation.** *Proposed, 17 Nov.*
(a) Bone and pore densities follow NIST ICRU-44 (1920 and 1060 kg/m^3) instead of Aubry 2003 (2100 and 1000), so the acoustic density equals the mass the CT sees. (b) True skull absorption end points (1.4 and 11.2 dB/cm at 0.5 MHz) are fitted to the Aubry 2022 benchmark values; Aubry 2003's own 0.2 and 8 dB/mm would roughly double the skull loss. (c) The CT prior uses Aubry 2003's nominal map, so its absorption is about twice the truth: a deliberately imperfect prior, but the size of the error is a choice. (d) The hidden sound-speed component has a standard deviation of about 220–250 m/s at `porosity_r2 = 0.5`, because the porosity-driven variance is dominated by the table/diploë contrast; Webb 2018 measured across whole fragments, which is a different variance. (e) Water and air constants use a 20 °C reference state, not 37 °C.

**D-015 — The CT prior is scanned in a slab aligned with the imaging plane.** *Proposed, 17 Nov.*
The imaging plane is oblique to the head axes; scanning every axial slice it crosses would take tens of minutes. A thin slab aligned with the plane is scanned instead (physically a tilted-gantry acquisition), so the central CT slice is the imaging plane. Cost: the slab is an isolated block, so beam hardening and photon noise are weaker than in a full head scan.

**D-016 — Development scale.** *Proposed, 17 Nov.*
The head is generated as a box region around the probe (default 80 mm at 0.5 mm) rather than a full head (6.8e7 voxels, about 8 GB). Tests and evals use small grids. Full-resolution runs are launched by the user.

**D-017 — Noise level of the demo and where the signal sits.** *Proposed, 17 Nov.*
At 2 MHz the skull of the default head costs about 33 dB two-way. With the `fus` default electronic SNR (−10 dB, itself assumed) the uncorrected blood signal is about 35 dB under the noise floor, so nothing can be reconstructed by any method. The demo configs set 20 dB, which puts the transcranial blood signal a few dB under the floor: the regime in which the problem is hard but not hopeless. This single number decides whether the main result is achievable, so it should be tied to a measured transcranial sensitivity (for example coded-excitation gains) before any conclusion is drawn.

**D-018 — Known limit: the statistical tier's speckle is far too optimistic.** *Open, 17 Nov. Found in independent review; E-FUS-022 failing.*
The statistical fidelity draws each power Doppler pixel from a gamma distribution whose shape is the ensemble length (200 frames), as if every frame were an independent speckle realisation. Explicit moving blood gives about 1 independent frame at 1 mm/s and about 7 at 20 mm/s in a 100-frame ensemble, so the datasets carry 14 to 81 times too little speckle variance. Every dataset generated so far, and every reconstruction metric computed on them, is flattered by this. A starting formula that matched the measurements: `effective_frames ~ min(n_frames, 1 + duration * speed / (1.06 * PSF width along the flow))`, which gives roughly 1.5 to 11 for the default ensemble. To fix: set `doppler.effective_frames` per pixel from blood speed and ensemble duration, regenerate the datasets, and re-run the reconstruction experiment.

**D-019 — Known limit: the ray backend ignores refraction, and that matters at 2 MHz.** *Open, 17 Nov. Found in independent review; E-FUS-021 failing.*
Through a flat 6.5 mm slab at 2500 m/s the straight-ray travel time is later than the refracted first arrival by more than the project's lambda/14 budget for every element more than 9.4 mm off axis: 61 % of the default 128-element aperture, reaching 0.66 period at the edge, where the straight ray is beyond the critical angle. The ray backend generates all dataset banks and both correction baselines, so corrupted and corrected images are consistent with each other but not with a refracting skull. With the ray backend the "true-skull correction" baseline also uses the very model that generated the data. Options: a bent-ray (eikonal) travel-time backend; restricting the receive aperture to f-number 1.6 or more with the existing `beamforming.f_number` option; or generating reference banks with k-Wave on a cropped grid.

**D-020 — Scope of the determinism guarantee.** *Proposed, 17 Nov.*
"Byte-identical for the same config, seed and code version" is tested for one machine at one BLAS thread (E-DATA-003, E-COMMON-001). Different thread counts, BLAS libraries or CPU architectures can change the last bit of floating-point results, and thresholds can turn that into discrete differences, so bundle hashes should not be compared between the Windows machine and the Mac. Provenance now marks results produced from uncommitted code with a `-dirty` suffix.

**D-021 — `bent_ray` is the production backend.** *Decided while building, 17 Nov. Supersedes the open status of D-019.*
Dataset banks and both correction models (CT-derived and true-skull) now come from the `bent_ray` backend: refracted first-arrival travel times from an eikonal solver, absorption along the bent path, angle-dependent interface transmission and no energy beyond grazing. Narrowing the receive aperture to where straight rays are valid was the alternative; it was rejected because it discards real signal between about 17° and the critical angle near 38°. `ray` stays for fast tests and E-FUS-021 stays failing as the record of its limit. Remaining gaps against full-wave physics: only the first arrival is kept (no later arrivals, no reverberation), and the backend is checked against k-Wave only on homogeneous slabs at low frequency. With `bent_ray` the "true-skull correction" baseline still uses the very model that generated the data.

**D-022 — Speckle follows from blood motion.** *Decided while building, 17 Nov. Supersedes D-018.*
The statistical tier's speckle variance is derived per pixel from the local blood velocity, the resolution cell and the ensemble duration (`fus.speckle`), instead of assuming that all 200 frames of an ensemble are independent. In the demo scene a typical brain pixel then has 1.2 to 1.7 independent frames: one power Doppler image is close to a single speckle look. The information about activation therefore lies in averages over many images and many pixels, not in single images; the demo configs now acquire 120 images per scene. Known biases of the model, in both directions: velocities are uniform inside a resolution cell, which makes diffuse microvascular blood decorrelate too slowly (pessimistic); the clutter filter's removal of slow blood is not modelled (optimistic, and important at 2 MHz, where 1 mm/s is a Doppler shift of only about 2.6 Hz); the reconstruction is handed the true frame counts.

**D-023 — The unknown skull is a CT model in medium space, used for its delays, calibrated by re-beamforming.** *Decided while building, 17 Nov. Replaces the per-element phase screen of the first reconstruction design.*
The skull model is a family of media built from the scene's CT image: HU-mapping constants within the CT package's ranges plus 16 smooth lateral modes of extra slowness in bone. Its parameters are calibrated per scene by maximising a focus criterion on re-beamformed data (time-averaged blood power over the beamformer's noise floor), starting from the nominal CT mapping. Reconstruction then works on condition averages (rest mean, task mean), not single images. Three choices to confirm: (a) the model is used for delays only, because its amplitudes are wrong by more than a decade and destroy the image; (b) re-beamforming is emulated at the operator level, since the datasets hold images and not channel data, and the criterion is computed on the expected time-averaged image; (c) one common amplitude per model is matched assuming a mean brain CBV of 0.03. The first design stays available (`--design screen`) with its evals.


**D-024 — Ultrasound in 3D: a 32 x 32 matrix probe imaging a volume, refraction through the skull in 3D.** *Decided by the user, 25 Nov. Supersedes D-003; changes the storage of D-006 and D-007 for 3D; extends D-015, D-021 and D-022.*
D-003 kept the ultrasound in 2D because a full-wave 3D grid at 2 MHz has about 10^9 points. The 3D move keeps full wave out of data generation (as D-008 already does) and uses the bent-ray model in 3D. The probe is a 32 x 32 matrix at 1-wavelength pitch (0.77 mm at 2 MHz, about 25 mm square), the layout of the 1024-element probe in Rabut et al., Nature Methods 16:994, 2019 (4D fUS in rats; element count from the paper's supplementary information, not checked against the full text). Four 2D storage and physics choices do not scale and are replaced:
1. Per-frequency Green's banks (about 42 GB per bank at 1024 elements x 31^3 nodes x 136 frequencies) are replaced by a ray-parameter bank: three float32 values per element and node, from which B(f) is rebuilt exactly (about 0.2 GB).
2. The dense operator `H` (about 4.3 GB per beamformer at 32^3 voxels) becomes sparse, with a support box that keeps 99 % of the energy.
3. A 3D eikonal solver, the same factored sweeping method as the 2D one.
4. Line-source physics is replaced by point-source physics: the spherical reference Green's function, transport-equation spreading, a 2D receive aperture, and a 3D resolution cell.
Provisional demo size, to be fixed after the timing gate: 2 MHz, 9 transmits (3 x 3 tilts over ±10°), 24 x 24 x 30 mm of 1 mm voxels, a 0.25 mm acoustic grid, about 48 frequencies, 120 images, under 1 hour and 12 GB per scene on the M5 Pro. Known limits carried over from 2D: first arrival only, no reverberation, fluid skull.

**D-025 — numba for the 3D eikonal and ray kernels.** *Decided by the user at the timing gate, 25 Nov.*
The 3D eikonal update written as numpy array operations costs about 11 µs per grid node per element on the M5 Pro, which projects to about 17 h for 1024 elements on a 5.2e6-node grid (40 x 40 x 50 mm at 0.25 mm). The same update as a numba kernel, parallel over elements, gives the same fields (to 3e-12 ns) at about 0.2 µs per node per element on the slab case, which projects to about 30 min for the demo. numba 0.68.1 is pinned in `pyproject.toml`. There is one implementation: the numpy prototype was replaced, not kept beside it. The alternative was a numpy-only coarse grid with element subsampling. It was rejected because 0.5 mm leaves the cortical tables 2 to 3 nodes thick, and interpolating delays between elements needs its own accuracy budget.

**D-026 — 3D ray amplitudes from point-source spreading in locally plane layers, not the transport equation.** *Decided while building, 26 Nov. Supersedes item 4's "transport-equation spreading" of D-024; the rest of D-024 stands.*
D-024 planned the 3D ray amplitude from the transport equation along the ray, `d ln A / ds = -1/2 c lap(T)`, with the Laplacian of the grid travel time. A prototype on a flat 6.5 mm, 2800 m/s slab showed that this cannot work with the first-order eikonal: below the slab its error has a kink along grid-aligned rays (it is second order on the axis and first order beside it), so the curvature read from neighbouring nodes is 13 % too small at 0.5, 0.25 and 0.125 mm alike, and the amplitude straight below the element is about 1 dB too high whatever the spacing (0.73 to 0.89 dB with the source off the nodes). Every ray straight below an element lies on such a line. The 3D backend therefore uses the amplitude of a point source in locally plane-parallel layers, the 3D extension of the 2D model that E-FUS-025 checks against k-Wave: the 2D in-plane tube factor times the out-of-plane factor `integral c ds / c_e` (derivation in `bent_ray3d.py`). It is exact in homogeneous media (E-FUS-029) and within 0.16 dB of layered ray theory through a flat slab (E-FUS-030). What is given up: focusing and defocusing by the curvature of the skull and by lateral sound-speed gradients, which the 2D model does not have either. A transport-equation amplitude would need a higher-order eikonal solver (for example the high-order factored sweeping schemes of Luo, Qian & Burridge 2014, SIAM J. Numer. Anal.; reference to verify) and stays a possible later upgrade.

**D-027 — The fastest end-to-end 3D run: statistical fidelity, dense operators, a 1 mm voxel cube, one 1 mm whole head.** *Decided 2 Dec, on the user's request for a working visual 3D simulator of the full setup "as fast as possible", with bottlenecks to be revisited afterwards. Extends D-024 step 6; the open decisions of the next steps (E-FUS-033, 034, 036, 031) are not settled by it.*
- **Fidelity:** statistical only. The 3D scatterer tier's frame loop is not built (next steps item 8).
- **Operators:** dense. The support box covers the whole voxel cube, so the displaced image of uncorrected beamforming is kept whole. This sidesteps E-FUS-034 (a box around each pixel keeps 1.7 % of the uncorrected image), at a cost that grows with the square of the voxel count.
- **Grids:** a 17 x 17 x 17 cube of 1 mm voxels on the probe axis from 12 to 28 mm deep (the activated cortex of seed 0 lies 15 to 18 mm deep and 12 mm across). Ray-bank ROI at 1 mm, one node beyond the cube. Acoustic grid at 0.5 mm: E-FUS-036 measures up to 0.15 period of travel-time error at this spacing below a tilted face, against the lambda/14 budget; accepted for now (option c of next steps item 1).
- **Head:** the whole head at 1 mm (`configs/head_full.yaml` settings), used for the physics and the display alike. Its skull is 4 to 5 voxels thick; the media are resampled at 0.5 mm from its signed-distance fields.
- **CT prior in 3D:** the existing plane-aligned slab scan with enough slices to cover the medium box in elevation, interpolated at the medium nodes.
- **Noise:** 20 dB electronic SNR against a 3D nominal blood echo (blood at the reference CBV filling the ROI volume), as the 2D demo.
- **Frequencies:** 100, the fewest the ROI's time window allows (`fus.window`).


**D-028 — One whole-head CT per 3D run.** *Decided 2 Dec, on the user's request. Supersedes the CT item of D-027.*
The 3D run scans every axial slice of the head once (`ct.simulate.simulate_ct`, 120 kVp fan beam, photon noise, filtered back-projection), as a patient's head CT is acquired, instead of a tilted slab under the probe. The CT-derived medium interpolates that CT at the medium nodes, the page shows its slices and its bone surface, and the run bundle stores it (`ct_hu`). This is one CT for everything, as in a real study; the slab's in-plane resolution (the head grid) and noise model are unchanged, but the voxels the medium reads now come from axial slices at the head grid's spacing (1 mm in the demo) rather than slices aligned with the probe. Slices are scanned in parallel processes; each draws its noise from its own stream (`("ct_photon_noise", iz)`), so the result does not depend on the number of processes. The 2D pipeline keeps its plane-aligned slab.


**D-029 — The goal is decoding: the simulator generates datasets for a non-invasive ultrasound BCI.** *Decided 3 Dec by the user. Reframes the README's stated aim (reconstruction) without removing it.*
The target application is a brain–computer interface reading brain activity with functional ultrasound through the intact skull (as pursued by companies such as Bridge Neurotech, whose public material names person-to-person skull variation as the core difficulty and uses a cranioplasty group as a reference). The primary output of the simulator is a decoding dataset: one simulated subject per seed (head, skull, CT), a task and rest design, the decoder's inputs (through-the-skull images, uncorrected and CT-corrected), labels, and references no real study has (the ground-truth blood volume, an ideally corrected image, and a perfectly paired no-skull image standing for a cranioplasty window). The primary metric is decoding accuracy; reconstruction and skull correction are judged by how much of the gap to the no-skull reference they close. The five series carry names and roles in this language (`data.types`: `TRUTH_TITLE`, `BEAMFORMER_TITLES`, `BEAMFORMER_ROLES`, `BEAMFORMER_DESCRIPTIONS`). Open before a dataset is released: labels that account for the hemodynamic delay, and the per-image speckle level (both in the change log of 3 Dec).


**D-030 — Score against the ground truth, not task labels.** *Decided 3 Dec by the user. Refines D-029's primary metric.*
Task/rest labels follow the task clock while the blood lags it by seconds, so 30 % of images carry a label their blood disagrees with and even the ground truth decodes at only 0.70; and a binary label discards how strong the response is. The two headline scores now compare the sensor's images with the simulator's ground truth directly (`recon.metrics`): **continuous decoding R^2** (`response_r2`): a cross-validated linear decoder (PCA, then least squares) predicts the true response strength a(t) of the activated patch from single images, the BCI score; and **image reconstruction R^2** (`reconstruction_r2`): how much of the true change-from-rest pattern each image explains inside the brain, with one gain and offset fitted on training images, the image-quality score. Both give exactly 1 for the ground truth and about 0 for noise. Task/rest accuracy, activation Dice, CNR and CBV correlation stay as diagnostics.


**D-031 — Noise and environment: measurement factors tuned live, physics factors as config.** *Decided 3 Dec by the user ("live sliders first").*
Every factor that only changes the measurement is tunable in the page without a new simulation: the expected image is linear in the blood volume, so each run saves basis images (the operator applied to the resting blood, to the task's patch and to three smooth random blood patterns), and the page rebuilds any combination, then draws motion, electronic noise and speckle with the run's own model (`fus.acquire.draw_power_doppler`) and rescores. Factors: electronic SNR, acquisition time per image (speckle looks and noise frames; at most the time between images), frame rate (noise frames only: faster frames add no independent blood looks), averaging over images, response strength, delay and block-to-block variability, heartbeat and breathing pulsation, spontaneous fluctuations (strength, correlation time), head or probe motion (rms, correlation time). Factors that change the sound or the CT need a new simulation and are config settings, all listed in `configs/sim3d_demo.yaml`: the seed (subject), gel thickness, probe position and tilt (new, `probe`), ultrasound frequency (new, `center_frequency`; the probe geometry stays at its 2 MHz design), plane-wave tilts and acquisition, skull effects, CT voltage, dose, kernel and noise, the HU map's uncertainty, the activated region and the task design. Not yet modelled: tissue clutter and the SVD filter in 3D (needs the 3D scatterer tier), air gaps in the gel, hair. Physiological amplitudes are assumed (a few percent), to verify against published fUS.


**D-032 — A positive control: every series without measurement noise.** *Decided 3 Dec, on the user's request to validate the decoding "in an imaginary world".*
With speckle and electronic noise switched off (`LabParams.measurement_noise = False`), every image is its expected value, an exact linear function of the brain's response. Two predictions were written down before the first control run: (1) the continuous decoding R^2 of the no-skull reference is above 0.99 (else the pipeline or the scoring is broken); (2) its reconstruction R^2 is below 1, by the imaging system's blur, which one gain and offset cannot undo. Through the skull, the control also separates the skull's two effects: with no noise its dimming costs nothing, so what is left in the reconstruction score is blur and displacement. Run with `scripts/decode_sim3d.py --control` and in the page (the "measurement noise" switch of the noise lab).

**D-033 — CT-guided reconstruction in the noise-free control.** *Decided 3 Dec, on the user's request to find the highest reconstruction score the CT can give, before going back to noise.*
In the control (D-032) a series' images are `Y = A X`, with `A` its true power Doppler operator. A method may use `Y`, the CT and the operator the CT predicts (`pred_<series>`: rays through the CT-derived medium, beamformed with the series' own speed model); it never uses `A` or the truth. Oracle rows use `A` and are bounds, not methods; anything tuned on the truth is labelled `[tuned on truth]`. Methods, in order of how much they assume:
1. Tikhonov inverse of the CT-predicted operator, strength by generalised cross-validation; the same with blood volume >= 0 (projected FISTA). (`recon.volume_inverse`)
2. Gaussian-prior MAP: mean and 100 principal components of blood volume in 1200 other heads (`scripts/make_prior3d_dataset.py`, seeds from 10000), solved exactly; the linear counterpart of 3.
3. Diffusion posterior sampling (`recon.volume_dps`): a 3D U-Net prior trained on the same heads (`scripts/train_prior3d.py`, 17^3 voxels padded to 20^3), the project's DPS with the CT-predicted operator as the measurement model. The mismatch between the CT-predicted and true operators acts as noise; its level is the per-pixel rms misfit of the method-1 solution (data only).
Scored by reconstruction R^2 (D-030) on one subject first (seed 0), then all 8 if a method helps. **Predictions, written before the first run:** (a) the oracle Tikhonov is above 0.95 on every series (no noise, so only the operator's null space limits it); (b) CT-guided Tikhonov beats the CT series as beamformed (0.447), but by less than the oracle does, because operator mismatch is amplified by the inverse; (c) the learned priors (2, 3) beat CT-guided Tikhonov, since they cannot put blood outside the brain's usual pattern; DPS is not expected to beat the Gaussian MAP by much on a 17^3 cube whose variation is mostly smooth.

**D-034 — A panel of reconstruction scores, and diffusion by projection.** *Decided 3 Dec, after the user saw a CT-corrected image that looked closer to the truth than a better-scoring one.*
(1) Reconstruction R^2 (D-030) stays, but no longer alone. It is a squared error, so it favours cautious, smooth estimates: the Gaussian MAP is a posterior mean, the estimate that minimises expected squared error, and wins R^2 with a nearly flat map. On subject 0 the CT-corrected image loses R^2 mostly in 5 % of voxels (87 % of its error), where it shows 14 % of the true change in the core of the response. Every method now reports `recon.metrics.reconstruction_panel`:
- R^2;
- Pearson correlation of the task-minus-rest maps;
- rank correlation inside the true response region (above 10 % of the peak). Not over the whole brain: 2875 of 3663 brain voxels have exactly zero true change, and ordering noise among those ties capped a perfect estimate at 0.72;
- half-maximum Dice;
- peak error and centroid error in mm.

A method improves on another only if no column gets clearly worse.

(2) DPS's likelihood-gradient guidance (D-033 method 3) does not fit the data even with the true operator. Its relative misfit was 1.3 to 1.5, worse than an empty image, and it diverged without its trust region: on the noise-floor scale the rows of `B` span seven decades. It is replaced by range-null-space sampling (DDNM, Wang et al. 2023). At every step the denoised estimate gets the update `x <- x + K (y - B x)`, and blood volume is kept >= 0. The update `K` is:
- the Tikhonov pseudo-inverse with a GCV strength, for the oracle;
- the linear-Gaussian update of the Gaussian prior with the D-033 mismatch level, for the CT-predicted operator.

All images of one sample share their noise draws (common random numbers): on the oracle this cut the error of the task change from 23 % to 2 %.

(3) The CT-predicted operator is 135 to 218 times too dim. A single factor of the operator is estimated from the data (`operator_gain`: the mean image over the operator's prediction for the prior's mean volume, within 10 % of the best factor), and CT-guided methods may use the calibrated operator. Why the CT-derived skull attenuates about 22 dB more than the true one is a simulator question in its own right, opened as a ROADMAP item.

**D-035 — Estimate the skull's hidden speed by posterior sampling with the physics in the loop.** *Decided 4 Dec by the user, choosing among three routes after step 5's first experiments (docs/PLAN-skull-speed.md, section 7).*
The part of the skull's sound speed the CT cannot see (`hidden_c`) is estimated from the subject's own ultrasound images. The other routes are set aside. A map learned from CT to speed cannot predict this part: in the simulator it is drawn independently of the porosity, and ten exact prior draws all scored below leaving it out. A network trained to read the speed off the data directly is set aside for now, because it needs thousands of simulated subjects and cannot show when it is wrong.
- **Unknown:** `hidden_c` on a 1 mm grid inside the skull of the acoustic box. Experiment 1 showed the operator needs it at about 1 mm.
- **Likelihood:** the marginal likelihood (evidence) of all of a subject's images, with the blood volume integrated out under the Gaussian prior (`recon.volume_inverse`), which experiment 2 showed peaks at the true skull. The blood volume is not sampled jointly with the speed at first. With the run's noise each image's blood volume is nearly unconstrained (per-image R^2 about 0.01 even with the true operator), and in blind deconvolution the joint maximum over image and blur prefers wrong blurs while integrating the image out does not (Levin, Weiss, Durand and Freeman, CVPR 2009 and 2011). The blood volume is reconstructed afterwards from the speed samples with the existing diffusion by projection (D-034). The joint form of blind posterior sampling (BlindDPS: Chung et al., CVPR 2023) is kept as a later comparison.
- **Forward model:**
  - Rays are frozen in the current medium and updated in an outer loop, about three times from the CT-visible skull (experiment 3).
  - Along frozen rays travel time is linear in the slowness. The delays and their gradient are computed without a matrix, by integrating along the rays and by the adjoint (spreading along the same rays), with the tracer's own stepping.
  - Amplitudes and absorption stay at the frozen rays' values: with the true ones the operator gains only 0.02 in PSF correlation.
  - The operator is assembled in torch with automatic differentiation, on a GPU. Only the medium's Green's functions depend on the speed; the beamformer weights and the reference Green's function are fixed.
- **Prior on `hidden_c`:** first a Gaussian field with the simulator's statistics (correlation length and RMS: an oracle on the statistics, not on the field). Then the learned conditional diffusion prior (`recon.speed_prior`), with the evidence's gradient as guidance.
- **First test:** subject 0, with criteria fixed before the run, and the Fisher information of the evidence at the true skull to count how many combinations of `hidden_c` the data determine.

---

**D-036 — 3D structure scores in the reconstruction panel.** *Decided 6 Dec, on the user's question whether anything besides R^2 scores the blood volume's 3D structure.*
R^2 and the map correlation compare voxel by voxel: they do not say at what scale an estimate is right or wrong. A smooth estimate with the right shape and a jagged one with the same voxel error score alike. `recon.metrics.reconstruction_panel` gains four columns, on the calibrated held-out changes that R^2 scores (`reconstruction_volumes`). The suffix says what is compared: `_map` is the task-minus-rest map, `_frames` is every image pooled.
- **`fsc_map_mm`, `fsc_frames_mm`: Fourier shell correlation** (van Heel and Schatz 2005), the standard resolution measure of 3D cryo-EM and, as its 2D ring version, of ultrasound localisation microscopy.
  - The estimate's and the truth's Fourier coefficients are correlated shell by shell in spatial frequency. The score is the finest period whose shell still correlates at 0.5 or more. 0.5 is the criterion for a map against a known model (Rosenthal and Henderson 2003); the 0.143 criterion is for half-maps.
  - It ignores amplitude within a shell: a blurred estimate with the right pattern keeps a high FSC. So `fourier_shells` also gives each shell's power ratio to the truth: above 1 is too much structure at that scale (texture), below 1 is too little (blur).
- **`ssim_map`, `ssim_frames`: 3D structural similarity** (Wang et al. 2004), with Wang's window and constants in 3D. Local means, contrasts and correlation are compared in a Gaussian window of 1.5 voxels, so blur and voxel texture both lower it.

The 0.5 threshold, window and constants are the published ones, fixed before any reconstruction was scored. The new columns are reported, not judged. Experiments 12 and 13 keep the D-034 columns they were pre-registered with. Whether the new columns join D-034's rule ("no column clearly worse") for later comparisons is for the user to decide.

**D-037 — Pooled reconstruction of the task response from noisy images.** *Decided 6 Dec, for experiment 15 (NEXT-STEPS item 3), while the user asked to keep working.*
With the run's noise, per-image reconstruction (D-033, D-034) gives R² about 0.01 for every operator, and its averaged task map ranks the CT formula above the true operator. For noisy images the task response is reconstructed once, from the difference of the mean task and rest images (`recon.volume_inverse.change_image`, `change_estimate`):
- **Noise:** each voxel's from the images' spread (data only). The images' noise is signal-dependent (experiment 7), so it is not one common level.
- **Prior:** `N(0, s² S)`, with `S` the blood-volume prior's covariance and `s` by maximum evidence (`CHANGE_SCALE_GRID`). That a change's spatial covariance has the shape of the volumes' is an assumption, to verify.
- **Scores:** the change-map columns of the D-034 panel (`recon.metrics.map_panel`). R² needs per-image estimates, which this method does not make.

The per-image reconstructions stay for the noise-free control.

**D-038 — A full-wave truth for the skull fit (experiment 16).** *Decided 6 Dec, after the user asked to scope and run the test ("Let's do this.").*
The skull fit has only been tested on data from its own bent-ray physics. Subject 0's true head is now also run through k-Wave (`fus.backends.fullwave3d`), and its full-wave operator replaces `op_skull_das` in a copy of the subject (`scripts/fullwave_greens3d.py`, `scripts/make_fullwave_subject3d.py`).
- **Grid:** 0.154 mm, a fifth of the pitch. That gives 3.1 points per wavelength at 3.09 MHz in the coupling water, the slowest medium, against `KWaveConfig.min_points_per_wavelength` of 3.
- **Time stepping:** CFL 0.3 of the fastest speed, float32, the default 20 µs reverberation tail and 20-point absorbing layer.
- **k-space reference speed `C_REF`** (`KWaveConfig.kspace_reference_speed`, new). With k-Wave's default, the largest speed (3,444 m/s in this skull), the scheme is exact in bone and off by about 1 % of phase speed in the soft tissue at the top frequency, about 2 rad over the path at 2 MHz (`fullwave_plan.phase_error_bound`, which now takes the reference speed). With `C_REF` the error is in the thin skull: E-FUS-039 measures 0.08 rad at CFL 0.3 against 3.1 rad with the default. Below the largest speed the scheme is only conditionally stable; `fullwave_solver.simulate` refuses a step beyond k-Wave's own limit (`check_stability`). For subject 0's absorbing head, k-Wave's limit is CFL 0.318 (0.381 without absorption); 0.3 is inside it, but k-Wave calls these limits estimates for heterogeneous media, so stage 0 of experiment 16 checks that the runs stay finite and decay.
- **Cost choice:** CFL 0.1 with the default reference would cost three times as much (about 110 A100-hours) and still leave 0.75 rad at the top frequency.
- **What the truth shares with the model** is listed in the plan (no shear; the same 1 mm latent fields; the same element model in `G_ref`; the ray run's effective frames).

## 3. Change log

### 2026-12-07 — Learned skull prior (experiment 11b) on subjects 1 and 2
- **What:** subjects 1 and 2's skull and blood-flow figures in `results/figures/subject_results/subject{1,2}/`, drawn as subject 0's were. Their fit outputs (`speeds.npz`, `result.json`, `recon_scores.json`, `op_start.npy`, `op_prior_mean.npy`, `op_final.npy`) and Slurm logs under `data/adroit/neuro-proj-speedprior-outputs/guide_speed/`. The run guide's reference table now lists all three subjects.
- **Why:** completes the user's request for the per-subject results on all three skulls.
- **Result:** the learned prior beats CT only on every subject. Skull RMS error: subject 1 355 → 218 m/s (oracle upper bound 174), subject 2 425 → 220 (oracle 197). Hidden r: 0.00 → 0.36 and 0.05 → 0.55 (oracle 0.60, 0.67). Blood-flow R² (noise-free, MAP): subject 1 0.74 → 0.84 (oracle 0.855, sensor alone 0.26); subject 2 0.65 → 0.77 (oracle 0.854, sensor alone 0.45). Mean over subjects 0 to 2: R² 0.64 (CT only) → 0.80 (learned prior). The fitted maps' evidence matches the true skull's (subject 1: 4945 vs 4940; subject 2: 3702 vs 3707).
- **Check:** the scores in the figures reproduce `result.json` and `recon_scores.json` (subject 2's CT-only R²: 0.648 in the figure, 0.649 in the scoring job).
- **Jobs:** fits 3512229 (3 h 02 min) and 3512231 (3 h 17 min) on one A100 each; scoring 3512233 and 3512234.
- **Files:** `results/figures/subject_results/subject1/`, `results/figures/subject_results/subject2/`, `data/adroit/neuro-proj-speedprior-outputs/guide_speed/`, `data/adroit/README.md`, `docs/RUN-learned-prior-subjects.md`, `ROADMAP.md`.
- **Evals:** none added or affected.

### 2026-12-06 — Per-subject results framed around the learned skull prior; how to run it on more subjects
- **What:** `scripts/animate_skulls3d.py` and `scripts/animate_recon3d.py` take `--seed` (the subject in the titles) and `--main NAME` (that column framed and in bold), and wrap long column names. `animate_skulls3d.py` also takes `--no-ct-visible` (drop the CT-visible start) and `--maps NAME=PATH:KEY` (any map of a `speeds.npz`, such as `start`, the CT formula's map), and puts `--maps` columns before `--hidden` ones. `animate_recon3d.py` calls the sensor columns "Sensor only (noise-free)" and "Sensor only (as recorded, noisy)". New figures for subject 0 in `results/figures/subject_results/subject0/`. The skull animation shows true skull, CT only (standard formula), CT + learned prior fitted to images (main result: experiment 11b) and the oracle upper bound (ideal start, true prior: experiment 8a). The blood-flow animation shows the same skulls' reconstructions beside the truth and the sensor alone. New `docs/RUN-learned-prior-subjects.md`: how to run experiment 11b on another subject on Adroit, check it, copy it back and draw these figures. Linked from `scripts/adroit/README.md`.
- **Why:** the user asked for results framed around experiment 11b, with explainable labels and 8a included, for all three subjects, and for instructions to repeat 11b on the other subjects. The Gaussian-prior fit (8a) is labelled an oracle upper bound because it starts from the idealised CT and uses the simulator's own prior statistics.
- **Check:** subject 0's scores reproduce the recorded ones. Skull RMS error: 344 m/s (CT only), 233 (learned prior), 141 (oracle). Blood-flow R²: 0.317 (sensor), 0.529, 0.778 and 0.775.
- **Files:** `scripts/animate_skulls3d.py`, `scripts/animate_recon3d.py`, `results/figures/subject_results/subject0/`, `docs/RUN-learned-prior-subjects.md`, `scripts/adroit/README.md`, `results/README.md`, `ROADMAP.md`.
- **Evals:** none added or affected.
- **Running:** experiment 11b on subjects 1 and 2 (jobs 3512229 and 3512231, scoring 3512233 and 3512234). Their figures follow when the fits finish.

### 2026-12-06 — Raw Adroit outputs added under data/adroit
- **What:** the raw outputs of both Adroit checkouts, as of 6 December 2026, under `data/adroit/`: `neuro-proj-outputs/` (from `neuro-proj/outputs`, commit 7d4dc64, 2.2 GB) and `neuro-proj-speedprior-outputs/` (from `neuro-proj-speedprior/outputs`, commit b26152a, 7.4 GB). That is 575 files: operators (`op_*.npy`, 96 MB each), exported subjects, simulations (`run3d.h5`), skull-speed fits, diffusion priors and Slurm logs, plus the records of the jobs cancelled that day (`cancelled_jobs/`). Pushed straight to `main` in parts under 1.5 GB, since GitHub caps one push at 2 GB. No file is over GitHub's 100 MB limit, so the files are in plain git, not LFS.
- **Why:** the user asked for the raw data in this repository.
- **Check:** a scan for keys, tokens and passwords found none. The pushed tree matches the staged file list (see the last part's commit).
- **Files:** `data/adroit/`, `results/README.md`, `ROADMAP.md`.
- **Evals:** none added or affected.
- **Note:** this adds about 9.6 GB to the history, so a full clone now downloads it. `git clone --filter=blob:limit=1m` or a sparse checkout skips it.

### 2026-12-06 — Animated 3D views of the three subjects' skulls
- **What:** new `scripts/animate_subject_skulls3d.py`. It rebuilds subjects 0, 1 and 2 from the config and their seeds (as `recon.skull_fit3d` does) and, one column per subject, draws: a 3D block of the skull between the probe and the imaging volume, its cut faces coloured by the true speed, turning as the animation runs; en face slices of the true speed, of the hidden speed (true minus CT-visible) and of the fitted hidden speed (8a for subject 0, experiment 9 for subjects 1 and 2); and a side slice from the probe down through the imaging volume, with the current depth marked. Outputs in `results/figures/subject_skulls/`: a static figure at mid-skull, a 40-frame GIF sweeping down through the skull and back, and a JSON with each skull's depth, thickness, hidden-speed RMS and fit scores.
- **Why:** the user asked for 3D animations of the three subjects' skulls and their depths, to make the problem easier to understand.
- **Check:** the fit scores come from each fit's `result.json` (PSF correlation 0.47 → 0.94, 0.73 → 0.89, 0.49 → 0.94; hidden r 0.83, 0.60, 0.67). The geometry is computed from the rebuilt media: skulls lie 6.5 to 17 mm deep, 4.5 to 7.5 mm thick (median 5.5, 6.5 and 5.5 mm), with hidden-speed RMS 260, 213 and 260 m/s. The 3D panel has no depth sorting: it is drawn back to front for a view from above, and the depth plane is overlaid on top.
- **Files:** `scripts/animate_subject_skulls3d.py`, `results/figures/subject_skulls/`, `results/README.md`, `ROADMAP.md`.
- **Evals:** none added or affected.

### 2026-12-06 — Animated slices through the true and fitted skulls
- **What:** new `scripts/animate_skulls3d.py`. For subject 0 it shows the skull's sound speed on the acoustic grid, en face slice by slice: the true skull, the CT-visible start, and the skulls fitted by experiments 8a, 11 and 11b. Each column shows its speed, its error against the true speed, and a side slice with the current depth marked. Inputs are the saved maps (`speeds.npz` of experiments 11 and 11b, 8a's `hidden.npy`). Outputs in `results/figures/skull_maps/`: a static figure at three depths that are at least half skull, a GIF sweeping down through the skull and back, and the scores.
- **Why:** the user asked for animations of the fitted skulls next to the reconstruction ones.
- **Check:** RMS speed error and hidden-speed correlation reproduce the recorded values: 8a 141 m/s and 0.83; experiment 11 302 m/s and 0.13; 11b 233 m/s and 0.54.
- **Files:** `scripts/animate_skulls3d.py`, `results/figures/skull_maps/`, `results/README.md`, `ROADMAP.md`.
- **Evals:** none added or affected.

### 2026-12-06 — Image-by-image comparison of experiments 11 to 13, with an animation
- **What:** new `scripts/animate_recon3d.py`. For subject 0 it shows, side by side: the true blood volume, the sensor's noise-free and noisy power Doppler, the MAP with the fitted (8a), experiment 11 and experiment 11b skulls, and the diffusion reconstructions of experiments 12 and 13c. Each frame has two rows. "As it looks" shows blood volume on the truth's range, with the sensor in dB. "Change from rest" shows every column through `recon.metrics.reconstruction_volumes`, the calibration R² scores, so all columns share one scale. Outputs in `results/figures/recon_comparison/`: a static figure (the two highest- and two lowest-response images and the task-minus-rest map), a 120-frame GIF with the peak voxel's time course, and the R² per column.
- **Why:** the user asked to see the ground truth, the raw sensor images and each model's output for experiments 11 to 13 on an equal footing, as animations.
- **Check:** the R² per column reproduces the recorded values: 0.775 (8a), 0.778 (11b), 0.142 (experiment 12), 0.345 (13c). Experiment 11's MAP gives 0.475, the noise-free sensor 0.317 and a single noisy sensor image 0.000.
- **Files:** `scripts/animate_recon3d.py`, `results/figures/recon_comparison/`, `results/README.md`, `ROADMAP.md`.
- **Evals:** none added or affected.

### 2026-12-06 — Paper-style figures of the skull fit (experiment 8a)
- **What:** new `scripts/plot_skull_fit3d.py`, after figures 3, 4 and 7 of Bureau et al. 2025 (Sci. Adv. 11, eadt9778). `results/figures/skull_fit_psf.png`: the true and fitted hidden speed through the skull, fitted against true per skull voxel, PSFs at 13, 20 and 27 mm for the CT-visible start, the fit and the true skull, and PSF correlation against depth. `results/figures/skull_fit_maps.png`: task maps of the truth and of the MAP with the CT formula's, the fitted and the true operator. Numbers in `results/figures/skull_fit_figures.json`.
- **Why:** the user asked for figures in that paper's style.
- **Check:** the figure's numbers reproduce the recorded ones (PSF correlation 0.468 and 0.942, hidden-speed correlation 0.83, MAP R² 0.595 and 0.775). A first draft swapped `reconstruction_volumes`' two outputs (true change first, estimate second) and showed the truth in every reconstruction column; fixed before committing.
- **Files:** `scripts/plot_skull_fit3d.py`, `results/figures/`, `results/README.md`, `ROADMAP.md`.
- **Evals:** none added or affected.

### 2026-12-06 — Small 3D result files copied into `results/`
- **What:** every small result file of the 3D work (result and score JSON, Slurm logs, figures, scratch scoring scripts, fitted `hidden.npy` fields, guided `speeds.npz` maps), from `outputs/` on the Mac and on Adroit, now in `results/` under its `outputs/` path. Includes experiments 2 to 15, the diffusion runs (D-033, experiments 12 and 13), the structure scores (D-036) and experiment 14's two finished fits (still running). `results/README.md` gains an index of folders by experiment and lists what is too large for git (operators, `run3d.h5`, priors, viewers); the 17 November 2D snapshot stays below it unchanged.
- **Why:** the results were only in ignored `outputs/` folders on two machines; the user asked for them in the repo.
- **Files:** `results/` (about 330 new files, 25 MB), `ROADMAP.md`.
- **Evals:** none added or affected.

### 2026-12-06 — One-page project summary with a comparison to established methods
- **What:** new `docs/SUMMARY.md`: abstract, approach, highlight results with the experiment behind each number, a comparison with CT-based correction, microbubble guide stars and echo-mode sound-speed estimation (with references), limits and next steps.
- **Why:** a short, citable statement of where the project stands, kept in the repo beside the plan it summarises.
- **Files:** `docs/SUMMARY.md`, `ROADMAP.md`.
- **Evals:** none added or affected; the summary only restates results already recorded in `docs/PLAN-skull-speed.md`.

### 2026-12-06 — Experiment 16 pre-registered: the skull fit on full-wave data (D-038)
- **What:**
  - New `fus.backends.fullwave3d`: k-Wave Green's functions of a 3D medium at given points. One simulation per element; the reference is shifted and mirrored in x and y; `G = G_ref × P_medium / P_ref`. Pieces are independent jobs.
  - `fus.greens3d.TabulatedGreens3D` lets every 3D synthesis and operator use tabulated Green's functions in place of a `RayBank` (`medium_greens_3d` looks them up).
  - `KWaveConfig.kspace_reference_speed` (new; default unchanged) is passed to k-wave-python's Python solver through a subclass in `fullwave_solver`, the one module that talks to k-Wave. A time step beyond k-Wave's stability limit is refused.
  - `fullwave_plan.phase_error_bound` takes the reference speed.
  - The 2D footprint and pitch checks are factored into `fullwave_plan.axis_footprints` and `whole_pitch_cells`, which the 3D plan reuses. `fullwave.tail_level_db` and `check_reference_level` are now public, for the same reason.
  - `data.volume.medium_grid_3d` takes an optional spacing.
  - New `scripts/fullwave_greens3d.py` (plan, reference, elements, assemble) and `scripts/make_fullwave_subject3d.py`.
  - `docs/PLAN-skull-speed.md` pre-registers experiment 16:
    - a stage-0 gate;
    - 16a, the fit closes half the gap from the CT start to the ray ceiling;
    - 16b, the hidden-speed correlation is at least 0.5;
    - 16c, fitted MAP R² beats the CT formula's by 0.05.
- **Why:** the user asked to scope and run the full-wave test of the skull fit: is it more than an inverse crime?
- **Files:** `src/neurosim/fus/backends/{fullwave3d,fullwave,fullwave_plan,fullwave_solver,config}.py`, `src/neurosim/fus/{greens3d,synthesis3d,operators3d}.py`, `src/neurosim/data/volume.py`, `scripts/{fullwave_greens3d,make_fullwave_subject3d}.py`, `scripts/adroit/{fullwave,fullwave_subject}.slurm` (new) and `refine_speed.slurm` (takes `SUBJECT` and `RUN`), `docs/NEXT-STEPS.md`, `evals/fus/test_e_fus_03{8,9}_*.py`, `tests/unit/fus/backends/test_fullwave3d.py`, `tests/unit/fus/test_chain3d.py`, `evals/REGISTRY.md`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.
- **Evals:** two new.
  - **E-FUS-038:** the 3D bank of a homogeneous medium equals the analytic Green's ratio, to within 1 %.
  - **E-FUS-039:** with the reference speed at `C_REF`, the phase through a 3,444 m/s slab at CFL 0.3 stays within λ/14; with the default it does not. It passes on the Mac: 0.08 rad against 3.1 rad.
  - E-FUS-038 passes on the Mac (CPU): largest error 1.3e-5.
  - Their registry rows were added with the generator's own row function, as for E-FUS-037: the other evals' result files are not on this machine.
- **Tests:** new 3D plan, recording-order, mirror-assembly, stability-guard and phase-bound tests, and the tabulated medium giving the operator of the bank it tabulates.

### 2026-12-06 — Experiment 15 result: pooled, the fitted skull's gain shows through the run's noise
- **What:** records experiment 15 in `docs/PLAN-skull-speed.md` (Adroit job 3511541, commit 5c8a193).
  - **15a passes:** pooling raises the true operator's map correlation from 0.34–0.38 (per-image MAP) to 0.70–0.76.
  - **15b passes on 2 of 3 subjects:** pooled, the fitted operator beats the CT formula by 0.245 and 0.080 in map correlation on subjects 1 and 2, other columns not clearly worse. Subject 0 gains 0.038, under the 0.05 bar.
  - The pooled fitted maps equal the pooled true ones (0.71–0.76).
  - `docs/NEXT-STEPS.md` records item 3 as done.
- **Why:** NEXT-STEPS item 3. Under noise the per-image reconstruction could not show a better skull.
- **Files:** `docs/PLAN-skull-speed.md`, `docs/NEXT-STEPS.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Experiment 15 pre-registered: pooled reconstruction of the task response from noisy images (D-037)
- **What:**
  - `recon.volume_inverse` gains `change_image`, `change_evidences`, `change_estimate` and `ChangeFit` (D-037), with `CHANGE_SCALE_GRID`. `log_evidences` and the new evidence share one `_image_spectrum`, a refactor with the same values.
  - `recon.metrics.map_panel` holds the change-map columns of `reconstruction_panel`, which now uses it; no values change.
  - New `scripts/score_noisy_change3d.py`.
  - `docs/PLAN-skull-speed.md` pre-registers experiment 15:
    - 15a, pooling helps: true-operator pooled map correlation +0.10 over the per-image MAP's on every subject;
    - 15b, the verdict: fitted beats the CT formula by 0.05 in pooled map correlation on 2 of 3 subjects, other map columns not clearly worse.
- **Why:** NEXT-STEPS item 3. Under noise the per-image reconstruction cannot show a better skull: it ranks the CT formula above the true operator.
- **Files:** `src/neurosim/recon/volume_inverse.py`, `src/neurosim/recon/metrics.py`, `scripts/score_noisy_change3d.py`, `tests/unit/recon/test_volume_inverse.py`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.
- **Tests:** three new: the change image and its standard error; the change evidence against scipy's Gaussian density; the scale recovered within a factor of two, with the estimate equal to the explicit posterior mean. 242 recon tests pass. No eval changes.

### 2026-12-06 — Two open items fixed: the best speed-prior weights, and noise fits on noise-free images
- **What:**
  - `recon.speed_prior.train_speed_prior` returns the averaged weights of the evaluation with the lowest mean held-out masked v loss, not the last ones, and `SpeedPriorResult.best_step` says which. `scripts/train_speed_prior.py` saves it.
  - `recon.evidence_torch.fit_signal_noise` raises a ValueError when the search drives the image covariance singular. Noise-free images have no evidence maximum: it grows as the noise goes to zero. This used to surface as a bare Cholesky error (run B3). `scripts/refine_skull_speed3d.py` refuses `--images clean --noise signal`.
  - `docs/NEXT-STEPS.md` marks both open items done and lists experiment 14 as running.
- **Why:** NEXT-STEPS open items 1 and 2. The held-out loss at the lowest noise level was best at step 11 000 and rose after it.
- **Files:** `src/neurosim/recon/speed_prior.py`, `src/neurosim/recon/evidence_torch.py`, `scripts/train_speed_prior.py`, `scripts/refine_skull_speed3d.py`, `tests/unit/recon/test_speed_prior.py`, `tests/unit/recon/test_evidence_torch.py`, `docs/NEXT-STEPS.md`, `ROADMAP.md`.
- **Tests:** two new; 239 recon tests pass. The existing `speed_prior.pt` is unchanged until a retraining; no eval changes.

### 2026-12-06 — Experiment 14 pre-registered: the hidden-speed prior without the simulator's hyperparameters
- **What:** `scripts/refine_skull_speed3d.py` gains `--hidden-correlation` and `--porosity-r2`, which replace the simulator's values (an oracle) in the hidden-speed prior. They are checked at load, and `result.json` records them as `prior_correlation` and `prior_r2`. `docs/PLAN-skull-speed.md` pre-registers experiment 14:
  - 8a's recipe on subject 0 with held-out images, over a 3 × 3 grid: correlation length 1.5 / 3 / 6 mm; `r2` 0.8 / 0.5 / 0.2, i.e. prior std ×0.5 / ×1 / ×2;
  - 14a, robust if every grid point reaches PSF ≥ 0.90;
  - 14b, the images can choose if the held-out-evidence choice reaches ≥ 0.90 and is within 0.02 of the grid's best.
- **Why:** NEXT-STEPS item 2: the prior's hyperparameters are one of the two oracles left in the skull fit; the user asked to keep working.
- **Files:** `scripts/refine_skull_speed3d.py`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`. Defaults unchanged (the simulator's values); no eval changes.

### 2026-12-06 — Experiment 13's samples scored for 3D structure (D-036)
- **What:** `docs/PLAN-skull-speed.md` gains the FSC and SSIM scores of experiment 13's diffusion samples (Adroit job 3511506, commit 5eb2810). 16 samples refine single frames from 3.2–3.9 to 2.8–3.1 mm and raise the map's SSIM by about 0.13. The isotropic step adds nothing beyond that. Single-frame SSIM (0.53–0.71) stays far below the MAP's (0.93–0.96), in line with 13's verdict.
- **Why:** D-036 said experiment 13's samples would be scored like the others when they landed.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Experiment 13 result: more samples halve the spread, the texture stays; the MAP stays
- **What:** records experiment 13 in `docs/PLAN-skull-speed.md` (Adroit jobs 3511412–3511414, commit e14aca8). Results against the pre-registered criteria:
  - **13a passes:** 16 samples cut diffusion's excess image spread by 60–66% (bar 40%). Experiment 12's spread was Monte Carlo error.
  - **13b fails:** the isotropic (Wiener) update's roughness is 2.27–2.37, above the MAP's on every subject and above experiment 12's.
  - **13c:** the recipe is not fixed. R² is 0.40–0.43 below the MAP's (bar 0.075), and diffusion improves on the MAP on no subject.
  - Best diffusion R² through a fitted skull: 0.33 / 0.47 / 0.48 (13a).
  - D-034 is unchanged and `recon3d_dps.py`'s defaults stay. `docs/NEXT-STEPS.md`: nothing running; diffusion for the blood on hold, with one open direction (the operator's remaining error in the data step's noise); the joint sampler is planned only if that works.
- **Why:** experiment 13 was pre-registered with the user's approval to fix experiment 12's diffusion recipe.
- **Files:** `docs/PLAN-skull-speed.md`, `docs/NEXT-STEPS.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — 3D structure scores of the existing reconstructions (D-036)
- **What:** records the D-036 comparison in `docs/PLAN-skull-speed.md` (Adroit job 3511428, commit 5eb2810; run script and outputs in `outputs/structure3d/`). It covers subjects 0–2: the truth, the sensor, Gaussian MAPs (true, CT formula, fitted, 11b operators; evidence noise level and 3 times it), and experiment 12's diffusion samples. Findings:
  - Diffusion's single frames carry the truth's structure only down to 3.2–3.9 mm, against 2.1 mm for the fitted MAP. Its excess power sits at the finest scales.
  - Smoothing the MAP (noise ×3) raises R² on every subject but lowers map SSIM on every subject.
  - 11b equals 8a on R² but not on structure (map SSIM 0.72 against 0.85).
  - FSC at 0.5 sits at the grid's limit for every good MAP on the 17-voxel grid.
- **Why:** the user asked whether a score of 3D structure ranks the approaches differently from R².
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No code, test or eval changes.

### 2026-12-06 — Generated data copied to Google Drive with rclone
- **What:** new `scripts/push_outputs.sh` copies an `outputs/` directory to a private Google Drive folder with `rclone copy`. It never deletes, skips unchanged files, verifies with `rclone check` and writes a `MANIFEST.txt` with host, time, git commit and sizes. `docs/NEXT-STEPS.md` gains a "Data" section with the Drive layout (`mac/`, `adroit-main/`, `adroit-speedprior/`), the one-time setup and how to fetch.
- **Why:** the user asked for the data to be pushed somewhere other than GitHub and chose Google Drive, all of it (about 12 GB). Adroit's `/scratch` is purged, and the handover needs the data as well as the code.
- **Files:** `scripts/push_outputs.sh`, `docs/NEXT-STEPS.md`, `ROADMAP.md`. No code, test or eval changes.

### 2026-12-06 — 3D structure scores: Fourier shell correlation and 3D SSIM (D-036)
- **What:** `recon.metrics` gains `fourier_shells` (per-shell correlation and power ratio), `fsc_resolution`, `structural_similarity` (3D SSIM) and `reconstruction_volumes` (the calibrated held-out changes of `reconstruction_outputs` as volumes). `reconstruction_panel` gets `fsc_map_mm`, `fsc_frames_mm`, `ssim_map` and `ssim_frames` from them. It now calls `reconstruction_outputs` once and computes R^2 from it, with the same value as before. New `scripts/score_structure3d.py` scores a subject's reconstructions on one footing: the truth, the unreconstructed sensor images, MAPs with any operator at chosen multiples of the evidence noise level, and saved diffusion samples. It writes the panel and the FSC curves.
- **Why:** D-036. The user asked for a score of the blood volume's 3D structure besides R^2.
- **Files:** `src/neurosim/recon/metrics.py`, `scripts/score_structure3d.py`, `tests/unit/recon/test_metrics.py`, `ROADMAP.md`, `docs/PLAN-skull-speed.md`, `docs/NEXT-STEPS.md`.
- **Tests:** five new tests: a band-split estimate whose FSC is 1 below a cut and near 0 above; pooling over images; the resolution's interpolation and limits; SSIM against its definition written out at an interior voxel; and blur, which keeps the coarse FSC but loses fine power and SSIM. The panel test checks the new columns for a perfect estimate. 237 recon tests pass. No eval changes: these are scores, not physics claims.

### 2026-12-06 — Experiment 11b result: the guided learned speed prior works from the real CT
- **What:** records experiment 11b in `docs/PLAN-skull-speed.md` (Adroit jobs 3511198 and 3511199; commit 97c761b). Final PSF correlation 0.801 from the real CT's formula (0.407) and the learned prior's mean (0.469): it works (band ≥ 0.79), the images add 0.33 (bar 0.10), and the diagnosis of experiment 11 holds (first move 0.161, bar 0.14). Correlation with `hidden_c` 0.54, RMS error 233 m/s. Its noise-free MAP R² is 0.778, level with 8a's 0.775. `docs/NEXT-STEPS.md` now lists experiment 13 as the running work, with 11b and 12 under results.
- **Files:** `docs/PLAN-skull-speed.md`, `docs/NEXT-STEPS.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Experiment 13: an update that leaves the rest to the diffusion prior, and more samples (pre-registered)
- **What:**
  - `recon.volume_inverse.isotropic_prior`: the Gaussian prior's isotropic version, whose `gaussian_gain` is a Wiener filter (a soft range/null-space split).
  - `recon.metrics.map_roughness` and `image_spread`, now in `reconstruction_panel` for every method.
  - `scripts/recon3d_dps.py --update {gaussian,isotropic}` (default `gaussian`, unchanged) and a truth reference row.
  - Pre-registers experiment 13 in `docs/PLAN-skull-speed.md`: 13a (16 samples), 13b (isotropic update), 13c (both, the verdict), on subjects 0 to 2.
- **Why:** experiment 12 left diffusion's R² at 0.14 to 0.24, with image-to-image spread 2 to 4 times the truth's and maps rougher than the MAP's. The user approved testing the data step and the sample count.
- **Files:** `src/neurosim/recon/{volume_inverse,metrics}.py`, `scripts/recon3d_dps.py`, `tests/unit/recon/{test_volume_inverse,test_metrics}.py` (3 new tests: the isotropic prior's variance and Wiener gain, roughness of a ramp, spread of a varying response), `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No eval changes.

### 2026-12-06 — Experiment 12 result: diffusion at the evidence's noise level still trails the MAP
- **What:** records experiment 12 (Adroit jobs 3511231 to 3511233; commit 7499d53) in `docs/PLAN-skull-speed.md`. With the fitted operators, diffusion's noise-free R² is 0.14 to 0.24 against the MAP's 0.78 to 0.86 on subjects 0 to 2, so by the pre-registered criteria the recipe is not fixed and diffusion does not improve on the MAP. The Gaussian MAP stays the reconstruction. The evidence's noise level did fix the average pattern (map correlation 0.48 → 0.84 on subject 0). R² stays low because diffusion invents image-to-image variation (2 to 4 times the truth's). Its maps are rougher than the MAP's (1.9 against 1.4 to 1.8), not smoother.
- **D-034 unchanged:** the evidence noise level did not make diffusion competitive, so no new D entry; `--noise-level mismatch` stays the default.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`. The diagnostic script ran on Adroit from `outputs/dps_evidence/rough12.py` (not committed: a one-off measurement, its output in `roughness.json`).

### 2026-12-06 — Experiment 12: roughness added to the reported scores, with the diagnosis of the jagged MAP
- **What:** before experiment 12's jobs started, adds the roughness of each task-minus-rest map to what it reports (no threshold), with a Mac diagnosis in `docs/PLAN-skull-speed.md`. The fitted skull's MAP is jagged (roughness 1.76 against the truth's 1.28) because of the operator's remaining mismatch, which the Gaussian prior's isotropic floor absorbs as voxel-scale texture: 76% of the error lies outside its 100 principal components.
- **Why:** the user saw that the reconstruction with the fitted skull lacks the truth's spatial continuity, and asked whether diffusion could fix it.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Handover note for the running experiments
- **What:** `docs/NEXT-STEPS.md`, for whoever continues after the merge. It lists the experiments still running on Adroit (11b: jobs 3511198 and 3511199; 12: jobs 3511231 to 3511233) with their commands, output paths, pre-registered criteria and what each outcome leads to. It also covers how to collect and record a result, the Adroit setup of this branch (paths, syncing code by git bundle, partitions), the next steps and the open items.
- **Why:** the user asked for a document someone else can take over from.
- **Files:** `docs/NEXT-STEPS.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Experiment 12: why diffusion trails the Gaussian MAP, and its fix (pre-registered)
- **What:** `scripts/recon3d_dps.py --noise-level evidence` gives the calibrated rows' projection update the noise level and gain of maximum evidence (`recon.volume_inverse.operator_evidence`, the MAP's rule in `score_operators3d.py`, reused rather than copied), and writes the MAP at that level next to each diffusion row. `mismatch`, the default, is the D-034 recipe unchanged. Pre-registers experiment 12 in `docs/PLAN-skull-speed.md`: subjects 0 to 2, the CT formula's and the fitted operators, with criteria for "recipe fixed" (diffusion R² within 0.075 of the MAP's on each subject) and "diffusion improves on the MAP" (the D-034 panel rule, on 2 of 3 subjects).
- **Why:** the diagnosis recorded with it. The D-033 noise level (the GCV-Tikhonov misfit) is 17 to 22 times below the evidence's for the CT and 8a operators, and the Gaussian MAP at that level falls from 0.775 to 0.257 R² (8a) and from 0.595 to 0.155 (CT), the level the diffusion rows reached. D-034's rule is kept as the default until the run decides; a change of recipe will get a new D entry.
- **Files:** `scripts/recon3d_dps.py`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No eval changes; the script's new path reuses tested functions (smoke run: the MAP rows reproduce 0.595 and 0.775).

### 2026-12-06 — Experiment 11b: the guided prior with a preconditioned proximal step (pre-registered)
- **What:** `recon.skull_speed3d.proximal_lbfgs` takes an optional `basis = (move, shape)`: the step `x − anchor = move(z)` is optimised over `z` (one function for both cases, no copy). `scripts/guide_skull_speed3d.py --step-basis skull` steps in the white noise of 8a's Gaussian hidden-speed prior, restricted to the skull; `voxels`, the default, is experiment 11's step unchanged. Pre-registers experiment 11b in `docs/PLAN-skull-speed.md`: the skull basis, 6 steps of 30 evaluations, refreeze every 2, with experiment 11's criteria and a check of the diagnosis (first move at least 10 times experiment 11's).
- **Why:** experiment 11's proximal steps moved the map by 2 to 4 m/s, too little to test the learned prior.
- **Files:** `src/neurosim/recon/skull_speed3d.py`, `scripts/guide_skull_speed3d.py`, `tests/unit/recon/test_skull_speed3d.py` (new test: the basis step solves the restricted quadratic proximal problem in closed form), `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No eval changes.

### 2026-12-06 — Experiment 11 result: the image guidance does not move the learned prior
- **What:** records experiment 11's guided draw in `docs/PLAN-skull-speed.md` (Adroit jobs 3510779 and 3510780; commit a1480c3). **Fails:** final PSF correlation 0.462 (band: below 0.6), against 0.469 for the prior's mean, so the images add nothing (bar: +0.10). The proximal evidence steps move the map by only 2 to 4 m/s RMS each, and the denoiser returns to the prior's mean between steps.
- **Diagnosis, to test:** `recon.skull_speed3d.proximal_lbfgs` restarts L-BFGS cold at every step (first step scaled by the gradient's L1 norm) with 8 evaluations, on raw voxels; 8a used 30 evaluations per restart on a whitened variable. The fix (preconditioned or warm-started proximal step) is a new pre-registered experiment, 11b, not run.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Experiment 11: the trained speed prior's unguided scores
- **What:** records the first training of the conditional speed prior (Adroit job 3510683, 20 000 steps, 81 min on an A100; dataset array 3510682, 39 heads) in `docs/PLAN-skull-speed.md`. Unguided, it removes most of the CT formula's mean error in the skull and lowers the RMS error by 10 to 30% on subject 0 and the 4 held-out heads (344 to 310 m/s on subject 0). Its spread is far too small (95% coverage 0.33 to 0.42), and its held-out loss at the lowest noise level rose after step 11 000 while training kept the last weights.
- **Opened:** keep the best held-out checkpoint in `scripts/train_speed_prior.py` (not changed now: experiment 11's guided run uses the registered weights).
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Experiment 10 result: knowing the blood does not improve the skull
- **What:** records experiment 10's oracle runs in `docs/PLAN-skull-speed.md` (Adroit jobs 3510649 to 3510652; commit bc22cb0). With the subject's own blood prior (10a) the final PSF correlation is 0.931 and the correlation with `hidden_c` 0.764; with the blood known (10b) 0.920 and 0.748. Both are below 8a (0.942, 0.826) and far below the pre-registered bar (0.97 or 0.876). By the pre-registered rule, blood-side diffusion (step 2 of the proposal) is dropped.
- **Also seen:** both oracles were still improving at their last ray update, and neither final skull scores above the true skull's evidence (8a's did), which points to the training heads' blood prior as the cause of experiment 9's overshoot. Their operators give a better noise-free MAP R² (0.837 against 0.775).
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Experiment 9 result: the refinement generalises to subjects 1 and 2
- **What:** records experiment 9's result in `docs/PLAN-skull-speed.md` (Adroit jobs 3510092, 3510093, 3510095, 3510096; commit bc22cb0). Experiment 8a's refinement, run unchanged, **works** on both new subjects by its pre-registered band: final PSF correlation 0.895 (subject 1, from 0.727) and 0.939 (subject 2, from 0.490), so the method generalises. The final operators also give the best noise-free MAP R² (0.855 and 0.854, against 0.773 and 0.640 for the CT formula).
- **Also seen:** the speed is recovered less well than on subject 0 (correlation with `hidden_c` 0.60 and 0.67 against 0.83), and on both subjects the final skull's evidence exceeds the true skull's, so the fit passes the truth; experiment 10's oracle runs test whether the blood prior causes it.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`. No code or eval changes.

### 2026-12-06 — Experiment 11: the learned speed prior guided by the images; a shared skull-fit setup
- **What:**
  - **New script:** `scripts/guide_skull_speed3d.py` (`scripts/adroit/guide_speed.slurm`) samples the conditional speed prior given the CT with a proximal evidence step at every reverse step (DiffPIR).
  - **New functions:**
    - `recon.skull_speed3d.proximal_lbfgs`, the proximal step.
    - `recon.skull_speed3d.frozen_operator`, speed to operator along frozen rays.
    - `recon.speed_prior.speed_tensor` (differentiable; `to_speed` now uses it).
    - `recon.speed_prior.load_speed_prior`, moved from `scripts/sample_speed_prior.py`.
    - `recon.control3d.run_ct`, the run's CT, moved from the same script.
  - **New module:** `recon.skull_fit3d` holds the subject setup that `refine_skull_speed3d.py` wrote inline: media, geometry, beamformer, images, frozen rays and re-traced operators. The refinement now uses it, unchanged in behaviour.
  - **Changed hook:** `GaussianDiffusion.sample`'s `project` hook now also receives the timestep. The DDNM projection of `recon.volume_dps` ignores it.
  - **Pre-registration** of experiment 11. The speed-prior dataset (40 heads) and training are submitted (Adroit 3510682, 3510683).
- **Why:**
  - The user asked to queue the proposal's step 3 alongside experiment 10.
  - The second shared script would otherwise have repeated the refinement's setup and physics chain.
- **Evals:** none.
- **Tests:**
  - `test_skull_speed3d.py`:
    - The frozen operator equals the operator of the frozen travel times and has a finite gradient.
    - The proximal step solves a quadratic proximal problem.
  - `test_diffusion.py`: the projection hook receives every sampling timestep.
  - All unit tests pass (938).
- **Files:**
  - Library: `src/neurosim/recon/{skull_fit3d,skull_speed3d,speed_prior,control3d,diffusion,volume_dps}.py`.
  - Scripts: `scripts/{guide_skull_speed3d,refine_skull_speed3d,sample_speed_prior}.py`, `scripts/adroit/guide_speed.slurm`.
  - Tests: `tests/unit/recon/{test_skull_speed3d,test_diffusion}.py`.
  - Records: `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-06 — Experiment 10: the refinement with the blood volume known (oracle bounds)
- **What:**
  - `recon.evidence_torch.complete_data_log_likelihood`: the likelihood of images whose blood volumes are known, with the gain from the data as in the evidence.
  - `--blood {prior,subject,known}` in `scripts/refine_skull_speed3d.py`: the training heads' Gaussian, a Gaussian of the subject's own true volumes, or the true volumes.
  - The pre-registration of experiment 10 (10a: subject Gaussian; 10b: known volumes), chosen by the user.
- **Why:** 10b bounds what any better blood estimate (diffusion EM, joint sampling) could do for the skull, before any of it is built.
- **Evals:** none.
- **Tests:** two unit tests in `tests/unit/recon/test_evidence_torch.py`:
  - With a prior of no spread, the evidence equals the complete-data likelihood.
  - The complete-data likelihood equals scipy's normal density, whatever the operator's scale.
  - All recon unit tests pass (226).
- **Files:** `src/neurosim/recon/evidence_torch.py`, `scripts/refine_skull_speed3d.py`, `tests/unit/recon/test_evidence_torch.py`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-06 — Propose how to bring diffusion priors into the skull fit
- **What:** a proposal in `docs/PLAN-skull-speed.md`, from published blind inverse problem methods (BlindDPS, GibbsDDRM, Fast Diffusion EM, LatentDEM, Rozet et al. 2024). The proposed order:
  1. Oracle bounds (experiment 10: this subject's own Gaussian blood prior; known blood volumes).
  2. Then diffusion EM on the blood, warm-started from 8a, only if the bounds show headroom.
  3. Independently, the evidence-guided diffusion skull prior that D-035 already planned.
- **Why:** the user asked whether guidance could combine the skull fit with the diffusion reconstruction. Nothing is decided or run.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-06 — Record run B3: with the speckle-noise model, the noise-free fit reaches PSF correlation 0.960
- **What:** the result of run B3, run B on noise-free images with the speckle-noise evidence (refinement job 3509889, scoring job 3510246).
  - The final operator's PSF correlation is 0.960, against the 0.79 criterion. Run B reached 0.69.
  - The correlation with `hidden_c` is 0.836.
  - The noise-free MAP R² is 0.750.
- **Why:** run B3 tested whether run B's limit was its noise model. It was, so run B's earlier reading is withdrawn.
- **Known defect:** on noise-free images, `fit_signal_noise`'s refit in the refinement script's scoring step fails a Cholesky factorisation. The noisy-image runs are not affected. B3's operators were scored with the one-noise-level evidence instead.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — Record experiment 6b: the images determine about 140 directions of `hidden_c`
- **What:** the result of experiment 6b, the Fisher count under the speckle-noise model, with 200 Lanczos steps (Adroit job 3510086).
  - At step 100, `N1` = 74, against experiment 6's 77.
  - At step 200, `N1` = 141, and it stopped rising from step 174. The degrees of freedom come to 140.
- **Why:** pre-registered once 8a worked. It bounds how much of `hidden_c` the images can resolve.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — Pre-register experiment 9: the refinement on subjects 1 and 2
- **What:** the pre-registration of experiment 9, which runs experiment 8a's refinement unchanged on two more subjects. Adds `scripts/adroit/subject3d.slurm` (simulate a subject and export its operators into `outputs/subjects/seed<n>`). `refine_speed.slurm` and `score_operators.slurm` take `SEED`, subject 0 by default. The existing multi-seed runs used an older config, so the subjects are simulated again.
- **Why:** every result of D-035 so far is from subject 0.
- **Evals:** none.
- **Files:** `scripts/adroit/subject3d.slurm`, `scripts/adroit/refine_speed.slurm`, `scripts/adroit/score_operators.slurm`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — Fisher information under the speckle-noise model; pre-register experiment 6b
- **What:** `HiddenSpeedFisher` takes one noise variance per pixel as well as one value. `scripts/fisher_skull_speed3d.py` gets `--noise signal`: the variance is `a + b ybar^2`, at its best for the true operator (`fit_signal_noise`). The Slurm wrapper passes `EXTRA_ARGS`. Adds the pre-registration of experiment 6b (the Fisher count with this model, 200 Lanczos steps).
- **Why:** experiment 6 counted with one noise variance, which experiment 7 showed ranks skulls wrongly; the plan fixed a recount if experiment 8a worked, and it did.
- **Evals:** none. The Fisher unit test now also runs with a per-pixel variance against finite differences.
- **Files:** `src/neurosim/recon/skull_speed3d.py`, `scripts/fisher_skull_speed3d.py`, `scripts/adroit/fisher_speed.slurm`, `tests/unit/recon/test_skull_speed3d.py`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — Reconstruct with experiment 8's skull estimates
- **What:** experiment 8's final operators through the Gaussian-prior MAP (Adroit job 3509887) and diffusion by projection (3509888). Noise-free MAP R² rises from 0.469 with experiment 4's estimate to 0.775 (8a) and 0.773 (8b), above the σ = 1 mm reference (0.701). Diffusion goes from 0.129 to 0.166 and 0.175, still limited by its recipe. Single noisy images score the same with every operator (R² about 0.007). Table in `docs/PLAN-skull-speed.md`.
- **Why:** to measure what the better estimate is worth in reconstruction.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — D-035 experiment 8: the speckle-noise refinement works (0.942); pre-register run B3
- **What:** the skull-speed refinement with the signal-dependent noise evidence (Adroit jobs 3509341 and 3509342) reaches an operator PSF correlation of 0.942 (experiment 4, one noise variance: 0.602). That passes the 0.79 mark. The fitted `hidden_c` correlates 0.83 with the truth, with an RMS error of 141 m/s against the field's 260. The operator match rises at every ray update, and the fitted speckle level ends at the true skull's value. Both evidence checks miss narrowly: the final scores 4 per image above the true skull, on fitted and held-out images alike, so a small misspecification remains but no overfitting. Adds the pre-registration of run B3 (run B with the speckle-noise evidence), which checks whether run B's stall at 0.69 came from its noise model. Results and reading in `docs/PLAN-skull-speed.md`.
- **Why:** experiment 7 showed the one-variance evidence ranked skulls wrongly. This tests whether fixing it fixes the estimate.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — Fix the signal-noise refinement on a GPU
- **What:** the noise parameters of `scripts/refine_skull_speed3d.py` now live on the CPU with `z`, and their variance moves to the device. On a GPU, L-BFGS failed to gather the gradients of `z` (CPU) and the noise parameters (GPU) into one vector, so experiment 8a crashed after its first evaluation (Adroit job 3509240; 8b, 3509241, was cancelled). Commit 9015277 had moved the parameter to the device; experiments 4 and 5 ran before it and are unaffected.
- **Why:** to run experiment 8.
- **Evals:** none.
- **Files:** `scripts/refine_skull_speed3d.py`, `ROADMAP.md`.

### 2026-12-05 — What a better skull buys in reconstruction
- **What:** experiment 4's operators and experiment 2's path operators through the Gaussian-prior MAP (Adroit job 3509023) and diffusion by projection (3509024). Noise-free, MAP R² rises slowly with PSF correlation (0.41 at 0.468, 0.47 for experiment 4's estimate at 0.602, 0.51 at 0.79) and steeply near the truth (0.70 at 0.958, 0.83 at 0.975); diffusion with the CT-guided recipe goes from 0.058 to 0.129 for experiment 4's estimate but only reaches 0.119 with a near-exact operator, so its recipe limits it. The CT formula's operator (PSF 0.404) gives the MAP 0.595, better than every estimate below PSF 0.88: PSF correlation misses something the reconstruction uses. With noise, single-image MAP scores are the same for every operator (R² about 0.01, the true one included). Tables in `docs/PLAN-skull-speed.md`.
- **Why:** to measure what a better skull estimate is worth in reconstruction.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — D-035 experiment 5, run B2: a larger budget does not help
- **What:** run B2 (noise-free, 5 ray updates of 40 evaluations; Adroit job 3508959) ends at PSF correlation 0.685 (run B: 0.692), its correlation with `hidden_c` falling from 0.62 to 0.52 while its evidence rises (13 464 against the truth's 25 000). Pre-registered reading: a local maximum or the frozen rays, not the budget. Table in `docs/PLAN-skull-speed.md`.
- **Why:** run B2's criterion, fixed before run B's result.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — D-035 experiment 7 passes; experiment 8 set up (refinement with signal-dependent noise)
- **What:** experiment 7 (Adroit job 3509022): with the noise variance `a + b ybar^2` the true skull's evidence (3576 per image) is above experiment 4's final skull's (3468) and the start's (3299), and peaks at the truth along experiment 2's path; all three criteria hold (with one variance the final skull led by 107). The fitted `b` at the truth (0.585) matches the run's measured speckle (0.60). `scripts/refine_skull_speed3d.py` gains `--noise signal` (`a`, `b` fitted along with `z`; every score also gets the signal-noise evidence); the history records `noise_parameters` instead of `sigma`. Experiment 8's criteria are fixed in `docs/PLAN-skull-speed.md` before its runs.
- **Why:** experiment 7's pre-registered consequence of passing.
- **Evals:** none.
- **Files:** `scripts/refine_skull_speed3d.py`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — D-035 experiment 5, runs A and B: not overfitting (a misspecified likelihood), and the search stops near 0.70 without noise
- **What:** results of `scripts/refine_skull_speed3d.py --hold-out` (Adroit job 3508899) and `--images clean` (3508900), commit 440235a. Run A: the final skull scores 1421 per image on 60 held-out noisy images, the true skull 1347, so a wrong skull explains unseen images better (not overfitting; the likelihood is misspecified); held-out evidence rises past the best update (PSF 0.652 at update 2, final 0.612), so it is no stopping rule. Run B: on noise-free images the true skull's evidence (25 000) is far above the final's (12 822), but the PSF correlation stops at 0.692 (0.711 after the first update, then slowly worse): the objective is right, the search stops on a lower maximum. Tables in `docs/PLAN-skull-speed.md`.
- **Why:** experiment 5's criteria, fixed before the runs.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — Reconstructions with any skull_das operator; Adroit wrappers for scoring
- **What:** `scripts/recon3d_dps.py` gains `--operators name=path ...` (each operator scored with the CT-guided row's recipe: one gain from the data, the Gaussian update at the D-033 mismatch level; the recipe is one local function shared with the CT row) and `--out`; volumes go next to the results file. `scripts/adroit/recon3d_dps.slurm` passes further arguments through and sets `PYTHONPATH` to the submitting checkout (it lacked the required `--prior-data`, so it could not run as written). New `scripts/adroit/score_operators.slurm` runs `scripts/score_operators3d.py` on CPUs.
- **Why:** to measure what a better skull estimate buys in reconstruction (experiment 4's start and final operators, and experiment 2's path as a reference curve), on Adroit.
- **Evals:** none.
- **Files:** `scripts/recon3d_dps.py`, `scripts/adroit/{recon3d_dps.slurm,score_operators.slurm}`, `ROADMAP.md`.

### 2026-12-05 — D-035 experiment 7: an evidence whose noise grows with the signal
- **What:** `recon.evidence_torch` takes a per-voxel noise variance, with the speckle form `signal_noise_variance` (`a + b ybar^2`, `ybar` the voxel's mean over the images) and `fit_signal_noise` (L-BFGS over `log a`, `log b` from three starts; the signal covariance is built once per operator; the Gaussian log-likelihood is one helper shared with `log_evidence`). `scripts/rank_noise_models3d.py` (`scripts/adroit/rank_noise_models.slurm`) scores operators under the one-variance and the signal-dependent noise models on the same images. `docs/PLAN-skull-speed.md` records why (run A's first held-out score: the fitted skull 1382.5 against the true one's 1347.2 on unseen images; the runs' noise variance `0.0056 + 0.60 s^2`, skewness 0.54) and fixes experiment 7's criterion before the run.
- **Why:** experiment 4's wrong maximum is not overfitting but a misspecified likelihood: the evidence assumes one noise variance where speckle grows with the signal.
- **Evals:** none. Unit tests: a per-voxel variance equal to a constant gives the constant's evidence; the fit recovers `a` and `b` of synthetic signal-dependent noise within a factor of two and beats every single variance. Unit suite: 933 passed.
- **Files:** `src/neurosim/recon/evidence_torch.py`, `scripts/rank_noise_models3d.py`, `scripts/adroit/rank_noise_models.slurm`, `tests/unit/recon/test_evidence_torch.py`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — D-035 experiment 6: Fisher information of the images in the hidden speed
- **What:** `recon.skull_speed3d.HiddenSpeedFisher` gives products with the Fisher information of a subject's images in the white noise `z` of the Gaussian hidden-speed prior, under the evidence's Gaussian image model (the mean and covariance of `recon.evidence_torch.image_moments`, now shared with `log_evidence`), with the rays frozen and the noise variance fixed. A product is the forward-mode derivative of the operator along a delay change (`recon.forward3d.pd_operator_jvp_3d`, `dH = 2 Re(conj(A) dA)`; the chunk loop and source interpolation are now shared with `pd_operator_3d`), whitened by the image covariance, pulled back by reverse mode and the frozen-ray adjoint. `recon.skull_speed3d.lanczos` finds the largest eigenvalues (full reorthogonalisation). `scripts/fisher_skull_speed3d.py` runs it at the true medium of subject 0 (`scripts/adroit/fisher_speed.slurm`); the reading of its counts is fixed beforehand in `docs/PLAN-skull-speed.md`. New seed stream `fisher_lanczos` (appended) for the Lanczos start.
- **Why:** experiment 4's estimate fit the noise; the Fisher information counts how many combinations of the hidden speed the images can set at all, which decides whether to fit the field freely, a few of its directions, or lean on a learned prior.
- **Evals:** none (a diagnostic). Unit tests: the operator's directional derivative matches a central difference; Fisher products match the Fisher matrix of central differences in a three-direction subspace (relative 7e-9); Lanczos matches `eigh`. Full unit suite: 931 passed.
- **Files:** `src/neurosim/recon/{skull_speed3d.py,forward3d.py,evidence_torch.py}`, `src/neurosim/common/seeding.py`, `scripts/fisher_skull_speed3d.py`, `scripts/adroit/fisher_speed.slurm`, `tests/unit/recon/{test_skull_speed3d.py,test_forward3d.py}`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-05 — One helper for the subject's true medium
- **What:** the subject's true medium on a grid, `apply_skull_effects(sample_frame(head, frame, grid, head.materials), cfg.effects)`, was written out in six scripts; it is now `data.volume.subject_medium_3d(head, frame, grid, cfg)`, used by all six (`refine_skull_speed3d.py`, `hidden_path3d.py`, `hidden_prior_ensemble3d.py`, `sample_speed_prior.py`, `speed_ceiling3d.py`, `make_speed_prior_dataset.py`). The scripts' outputs do not change. `data.volume.build_volume_scene` keeps its own sampling (it also samples the voxel grid from the same frame).
- **Why:** CLAUDE.md section 2 (no duplication); found while adding a seventh copy for experiment 6.
- **Evals:** none affected. Unit suite: 931 passed.
- **Files:** `src/neurosim/data/volume.py`, the six scripts above, `ROADMAP.md`.

### 2026-12-05 — D-035 experiment 5: held-out and noise-free refinements, criteria fixed before the runs
- **What:** `scripts/refine_skull_speed3d.py` gains `--images clean` (fit the noise-free images `A X` in the noisy images' units) and `--hold-out` (fit the even-numbered images; score each ray update's frozen operator, and the start, final and true operators, on the odd-numbered ones too). The evidence scoring is one local function instead of an inline block. The Slurm script of experiments 4 and 5 moves into the repo as `scripts/adroit/refine_speed.slurm` (extra arguments through `EXTRA_ARGS`, 3.5 h limit). `docs/PLAN-skull-speed.md` fixes the criteria of experiment 5 before the runs: is experiment 4's wrong maximum overfitting to the noise draw, the noise itself, the search, or the objective.
- **Why:** experiment 4's final skull scored above the true one; these two runs tell the causes apart. Run B2 (noise-free, 5 ray updates of 40 evaluations) was added before any result of run B, to tell a budget limit from a local maximum.
- **Evals:** none.
- **Files:** `scripts/refine_skull_speed3d.py`, `scripts/adroit/refine_speed.slurm`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-04 — D-035 first test (experiment 4): partial, 0.602; the evidence prefers a wrong skull
- **What:** `scripts/refine_skull_speed3d.py` on subject 0 (Adroit job 3507478, commit 3853382, 119 min). Fitted to the 120 noisy images from the idealised CT, the re-traced operator reaches PSF correlation 0.602 (start 0.468; criteria fixed beforehand: 0.79 works, below 0.6 fails), so the result is partial. The final skull's evidence (1457 per image) is above the true skull's (1350), with the same scoring function, and the estimate correlates 0.39 with the true `hidden_c` at an RMS error (294 m/s) above the field's own RMS (260). The second ray update was closer to the truth (0.635, correlation 0.46) than the third. So the data carry information about the field, but the objective's maximum lies away from the truth. Next: the same run on noise-free images, and the Fisher information at the truth. Outputs and log are in `outputs/refine_speed/` (Mac and Adroit).
- **Why:** the first test of D-035.
- **Evals:** none.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-04 — D-035 refinement: fits a 20 GB GPU, beamformer built once
- **What:** `recon.forward3d` sizes its frequency chunks to a quarter of the GPU's free memory (the CPU keeps the fixed size), so the demo's refinement fits the 20 GB GPU slices of Adroit's queue as well as an A100. `delay_model_3d` takes an optional `beamformer`, so `scripts/refine_skull_speed3d.py` builds the conventional beamformer's weights once instead of at every ray update, and logs the freeze and factor times of each update. Chunking changes only the rounding.
- **Why:** the GPU queue had only 20 GB slices free; the A100s were all busy.
- **Evals:** none affected. Unit tests unchanged and passing.
- **Files:** `src/neurosim/recon/forward3d.py`, `scripts/refine_skull_speed3d.py`, `ROADMAP.md`.

### 2026-12-04 — D-035: the differentiable chain from hidden speed to evidence; experiment 4 criteria
- **What:**
  - `fus.operators3d.operator_factors_3d`: the arrays `psf_operator_3d` multiplies, exported (as `fus.operators.operator_factors` in 2D).
  - `recon.forward3d`: the dense 3D power Doppler operator in torch, differentiable in the bank's delays; frequency chunks are recomputed in the backward pass. Equal to `data.volume.dense_pd_operator` within 2e-4 of its peak; gradient equal to a central difference within 1e-6.
  - `recon.evidence_torch`: the evidence of `recon.volume_inverse.log_evidences` with the data gain, by Cholesky, differentiable in the operator and the noise level (equal within 1e-10).
  - `recon.skull_speed3d`: frozen travel times as a torch function (backward = the frozen-ray adjoint), and the Gaussian hidden-speed prior as filtered white noise. The filter is the simulator's own (`head.fields.grid_random_field`, checked equal). The scale follows from the CT-visible skull and r2, as in `head.microstructure.hidden_sound_speed`. The unknown lives on the medium grid (0.5 mm) inside the skull; its effective resolution is set by the prior's 3 mm correlation length, and it matches the grid of `recon.speed_prior`.
  - `scripts/refine_skull_speed3d.py`: the first test of D-035 on subject 0. Its criteria are fixed in docs/PLAN-skull-speed.md (step 5, experiment 4) before the run.
- **Why:** D-035.
- **Evals:** none added (the unit tests check agreement with the existing numpy code; the physics is that of the evals already covering it).
- **Files:** the modules and script above, `tests/unit/recon/test_forward3d.py`, `test_evidence_torch.py`, `test_skull_speed3d.py`, `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-04 — D-035: the skull's hidden speed from the data; travel times along frozen rays and their gradient; eval E-FUS-037 (failing)
- **What:**
  - D-035 (decided by the user): estimate `hidden_c` on a 1 mm skull grid from the subject's images, with the physics in the loop: the evidence of all images (blood volume integrated out) as the likelihood, a prior over the speed, rays frozen and updated in an outer loop, the operator in torch.
  - `fus.backends.frozen_ray3d`: `freeze_rays` keeps the eikonal fields of a medium's bank (1.65 GB for the demo); `travel_times` integrates any slowness along those rays; `travel_time_gradient` is its adjoint, the gradient of a weighted sum of travel times with respect to every node's slowness; `frozen_bank` puts the frozen delays into the medium's bank. Demo timings (Mac): freezing 78 s, travel times 6.9 s, gradient 7.3 s. With the freezing medium's own slowness it gives back the bank's delays exactly, and with the true skull along CT-visible rays it reproduces experiment 3 (105.35 ns RMS).
  - `fus.backends.bent_ray3d`: the ray step is now one function, `_advance`, used by the tracer and by the frozen rays, so both walk the same rays; `grid_bounds` and `ray_steps` replace the step settings computed inline; `trace_bent_rays3d` and `bent_ray3d_bank` take an optional `keep_field`. The bank is bit-identical to before (checked on a slab with 1.2 us of delay).
  - **E-FUS-037 fails.** Along rays frozen in a tilted slab, a hidden-speed-like change (RMS 9 to 74 m/s) gives a mean error that is positive and grows as the square of the change (0.7, 2.5, 8.7, 33 ns), as Fermat's principle predicts. The spread around it, though, is first order: fitted exponent 1.23 against 1.6 to 2.4. Diagnosis:
    - The spread does not shrink on a 0.25 mm grid. It is the same for rays along grid axes or diagonals and for oblique ones, so it is not the eikonal artefact of D-026.
    - The likely cause is that the tracer's re-traced travel time is not stationary with respect to its own path. E-FUS-036, also failing, finds its times up to 0.085 period from the least-time value. To verify.
  - **In practice:** the change of delays that frozen rays predict correlates 0.90 with the tracer's own change at every size, with an error of 43 to 49 % of it. Gradient steps go the right way, and each ray update makes the model exact again. This is enough to build the refinement on; the cause stays an open item.
  - The registry row of E-FUS-037 was added with the generator's own row function: the result files of the other evals are not on this machine, and regenerating the whole file would have marked them "not built".
- **Why:** D-035 needs travel times and their gradient for any candidate skull without re-tracing every time.
- **Evals:** E-FUS-037 added (failing). E-FUS-029, 030 and 036 rely on the refactored tracer; its output is unchanged.
- **Files:** `src/neurosim/fus/backends/frozen_ray3d.py`, `src/neurosim/fus/backends/bent_ray3d.py`, `tests/unit/fus/backends/test_frozen_ray3d.py`, `evals/fus/test_e_fus_037_frozen_ray_second_order.py`, `evals/REGISTRY.md`, `ROADMAP.md`, `docs/PLAN-skull-speed.md`.

### 2026-12-03 — Skull-speed plan, step 5: frozen rays are not accurate enough; prior draws do not help
- **What:**
  - Experiment 3 (scratch script on the Mac, commit 0b4741a, criterion fixed in that commit): rays traced through the CT-visible medium, with the true medium integrated along them, give delays 105 ns RMS from the true bank (limit 36 ns; the CT-visible medium's own rays: 327 ns) and an operator with PSF correlation 0.888 (limit 0.95). Both fail. The frozen times are 65 ns too long on average, the sign Fermat's principle predicts. A control (CT-visible medium along CT-visible rays) reproduces the CT-visible bank to float32 rounding, so the failure is ray bending, not the construction. The refinement needs ray updates in an outer loop.
  - The same check with rays frozen halfway (a = 0.5; criterion fixed in commit 9bbadb0): delays 41.6 ns RMS (fails narrowly), operator PSF correlation 0.969 (passes). The error falls by 2.5 when the change halves, so about three ray updates along the path meet both criteria.
  - Oracle prior ensemble (Adroit array 3504943, tasks 0 to 12): ten exact prior draws of `hidden_c` are unrelated to the true field (correlation −0.21 to 0.17) and all have lower evidence than the CT-visible map (1819 to 4357 per image against 5008, noise-free, coarse grid). Tasks 13 to 34 cancelled; rescoring on the fine grid is Adroit job 3505331.
- **Why:** to decide whether a frozen-ray surrogate can carry the step-5 refinement, and whether sampling the prior can stand in for it.
- **Evals:** none (diagnostics).
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-03 — Skull-speed plan, step 5: the operator needs `hidden_c` to 1 mm, and the noisy data can find it locally
- **What:**
  - Experiment 1 (Adroit array 3504934; side session): the operator rebuilt with the true `hidden_c` smoothed by σ reaches PSF correlation 0.994, 0.958, 0.790, 0.664, 0.553 at σ = 0.5, 1, 2, 3, 5 mm; the skull mean of `hidden_c` alone gives 0.458 (CT-visible: 0.468). So step 5 must estimate a field at about 1 mm, not the few global constants the plan first proposed.
  - Experiment 2 (`scripts/hidden_path3d.py`, Adroit array 3505007, commit d858b32; scored on the Mac): along a × the true `hidden_c`, the evidence of the noisy images rises monotonically from a = 0 to 1 (592 to 1351 per image), peaks at the truth (a = 1.1: 1343, a = 1.25: 1220) and orders the smoothed maps as the PSF correlation does. All three conditions fixed before the run hold (docs/PLAN-skull-speed.md, section 7): a refinement guided by the data is worth building.
  - **A scoring error, found and fixed before concluding:** maximising the evidence over the 17-level noise grid of `scripts/recon3d_control.py` (steps of ×1.78) costs up to about 400 per image (n (Δ ln σ)² with n = 4913), more than the differences between operators, and made the noisy path non-monotone (conditions 1 and 2 failed). `recon.volume_inverse.EVIDENCE_COMPARISON_GRID` (321 levels, same range) resolves the maximum to under 1 per image and is used wherever evidences are compared (`scripts/score_operators3d.py`, `scripts/hidden_prior_ensemble3d.py`). The criterion is unchanged; both scorings are kept. The reconstruction control keeps its coarse grid, so its results do not change.
  - With the run's noise, the per-image Gaussian MAP R² is about 0.01 for every operator, the true one included (1.00 noise-free): the noise-free control (D-033) hides how much the noise alone costs.
  - Timing (Mac): one rebuild is a 69 s bank (almost all eikonal solving; tracing is 0.2 s per 83 elements) plus 76 s of operator assembly.
- **Why:** to decide what step 5 has to estimate and whether the data can guide it.
- **Evals:** none (diagnostics).
- **Files:** `docs/PLAN-skull-speed.md`, `src/neurosim/recon/volume_inverse.py`, `scripts/score_operators3d.py`, `scripts/hidden_prior_ensemble3d.py`, `ROADMAP.md`.

### 2026-12-03 — Skull-speed plan, step 5 tooling: hidden-speed ensembles, evidence scoring, a conditional speed prior
- **What:**
  - `scripts/hidden_prior_ensemble3d.py`: rebuilds the `skull_das` operator for exact prior draws of `hidden_c` given the true porosity (streams `("hidden_soundspeed", k)`, k ≥ 1), or for draws of a learned prior, and scores each against the truth and the data; an aggregate step adds the mean operator and the evidence-weighted MAP. The ceiling of "sample from a prior given the CT, weight by the data".
  - `scripts/hidden_path3d.py`: operators along a path from the CT-visible skull to the true one (`alpha_<a>`: a times the true `hidden_c`; `sigma_<s>mm`: `hidden_c` smoothed in the skull). `scripts/score_operators3d.py` scores saved operators against the truth and against both the noise-free and the noisy images of the run.
  - `recon.volume_inverse.operator_evidence`: one gain from the data, then the type-II maximum-likelihood evidence and the Gaussian-prior MAP, the rule of `scripts/recon3d_control.py`, now shared. `recon.control3d.noisy_images`: the run's simulated power Doppler images in the control's units (divided by the noise floor, minus its expected power of 1; on seed 0 a fit gives slope 1.002, offset 1.000).
  - `recon.speed_prior`, `scripts/make_speed_prior_dataset.py`, `scripts/train_speed_prior.py`, `scripts/sample_speed_prior.py`: a conditional diffusion model of the speed residual (true minus the CT formula's map) given the CT, on the acoustic box; `UNetConfig.in_channels` lets the U-Net take conditioning channels (default 1: existing checkpoints load unchanged). Not trained yet.
  - Duplication removed: the inverse settings copied in four scripts (`GCV_ALPHAS`, `GAUSSIAN_PRIOR_COMPONENTS`, `EVIDENCE_SIGMA_GRID`) now live in `recon.volume_inverse`; `mismatch_sigma` moved there from `recon.volume_dps` (plain numpy, so the CPU-only control script no longer imports torch through it).
- **Why:** step 5 of docs/PLAN-skull-speed.md, after step 1 showed a CT-only map cannot fix the operator.
- **Evals:** none (diagnostics). Unit tests: `tests/unit/recon/test_speed_prior.py`, `test_control3d.py`, and `operator_evidence` in `test_volume_inverse.py`; 912 unit tests pass.
- **Files:** the scripts and modules above, `src/neurosim/recon/unet.py`, `src/neurosim/recon/volume_dps.py`, `scripts/recon3d_control.py`, `scripts/recon3d_dps.py`, `scripts/plot_recon3d.py`, the tests, `ROADMAP.md`.

### 2026-12-03 — Skull-speed plan, step 1: a CT-only speed map cannot fix the operator
- **What:** step 1 of docs/PLAN-skull-speed.md run on subject 0 (`scripts/speed_ceiling3d.py`, commit 7d4dc64, Adroit array 3504906). The `skull_das` operator rebuilt through the CT-visible speed (true speed minus `hidden_c`, true density and absorption) has PSF correlation 0.468 with the true operator, against 0.404 for the exported CT operator. The rebuild through the true medium reproduces the true operator (PSF correlation 1.000, shape error 1e-4). The plan's gate (≤ 0.6, fixed before the run) says most of the gap is `hidden_c`: steps 2 to 4 are skipped, and step 5 (estimating the speed from the ultrasound data) is next, pending the user's decision. A delay proxy on four held-out subjects agrees: straight-column travel times differ from the truth by 240 to 285 ns RMS across the box for the CT map, of which 235 to 263 ns is `hidden_c` and 89 to 102 ns the CT's own error (period 500 ns). An exploratory first look at step 2 (scratch scripts, fitted on seeds 1 to 4) found that recalibrating HU_bone and c_bone removes the CT's slow bias (2314 → 2470 m/s against 2516) but not the delay pattern (95 → 100-115 ns), and that Wiener sharpening has little to gain (fitted CT blur σ = 0.56 voxel in-plane, 0.42 along z). The skull is too thick mostly because the CT scans material fractions taken from 1 mm voxel-centre labels, with no partial volume, while the acoustic medium's edges come from the signed distance at 0.5 mm; recorded in the plan as a limitation of the CT model (D-028).
- **Why:** the plan's first gate decides whether CT-only work is worth doing.
- **Evals:** none added or changed (a diagnostic). The plan's proposed E-DATA-015 and E-DATA-016 are not built, since steps 2 to 4 are skipped.
- **Files:** `docs/PLAN-skull-speed.md` (status line, section 7), `ROADMAP.md`.

### 2026-12-03 — Step-1 tooling of the skull-speed plan: CT-visible speed and operator agreement
- **What:**
  - `head.ablations.remove_hidden_sound_speed`: the medium with `hidden_c` taken out of the sound speed, the most a CT-only speed map can recover; density and absorption unchanged.
  - `recon.metrics.operator_agreement`: the gain (dB), shape error and PSF correlation of a predicted operator against the true one, the metric of the plan's section 2 and of the proposed E-DATA-016. It replaces the scratch scripts' version, which averaged every 7th row; on the exported operator of seed 0 every row gives PSF correlation 0.404 (0.40 strided), gain +19.8 dB, shape error 0.957, as before.
  - `scripts/speed_ceiling3d.py`: rebuilds the `skull_das` operator through the CT-visible medium (or the true one, as a check) and scores it; also reports the speed maps' errors on the medium box.
- **Why:** step 1 of docs/PLAN-skull-speed.md, the gate that decides whether CT-only work is worth doing.
- **Evals:** none (a diagnostic). Unit tests in `tests/unit/head/test_ablations.py` and `tests/unit/recon/test_metrics.py`.
- **Files:** `src/neurosim/head/ablations.py`, `src/neurosim/recon/metrics.py`, `scripts/speed_ceiling3d.py`, the two test files, `ROADMAP.md`.

### 2026-12-03 — Plan: a better skull sound-speed map (docs/PLAN-skull-speed.md)
- **What:** a written plan, no code. Operator rebuilds on subject 0 (scratch scripts; Mac and Adroit job 3504887) swapped the CT-derived medium's maps for the true ones one at a time. True sound speed alone takes the CT-predicted operator's PSF correlation from 0.42 to 0.98; true density or absorption alone leaves it at about 0.4. So the sound-speed map, not absorption or density, causes the operator's shape error. The CT's bone is too slow (2333 vs 2474 m/s mean in true bone) and too thick (13 vs 11 voxels through the probe centre). The plan's first step measures how much of that gap a CT-only map could close at best, `hidden_c` aside. Hand-written correction, a learned CT-to-speed map, and estimation from the ultrasound data follow, each behind a gate fixed in the plan.
- **Why:** CT-guided reconstruction fails (R^2 0.03) while the same method with the true operator reaches 0.99 (D-034).
- **Evals:** none added. E-DATA-015 and E-DATA-016 are proposed in the plan, with thresholds.
- **Files:** `docs/PLAN-skull-speed.md`, `ROADMAP.md`.

### 2026-12-03 — Metric panel and diffusion by projection (D-034); why the CT-predicted operator is too dim
- **What:**
  - `recon.metrics.reconstruction_panel` and its parts: `rank_correlation`, `peak_distance`, `centroid_distance`, `task_change_map`. `recon.control3d.Subject` gains `panel`, `score`, `volumes` and `noise_floor`; `scripts/export_operators3d.py` saves each series' noise floor.
  - `recon.volume_dps` is rewritten: "projection" guidance (DDNM range-null-space update) next to the old "gradient" one, and shared noise across the images of a sample (`GaussianDiffusion.sample(..., project=, shared_noise=)`). `recon.volume_inverse` gains `tikhonov_gain`, `gaussian_gain`, `operator_gain` and an eigendecomposition-based `log_evidences` (the Cholesky failed at the oracle's tiny noise level).
  - `scripts/recon3d_control.py` and `scripts/recon3d_dps.py` print the panel for every row; `scripts/adroit/recon3d_dps.slurm` runs the diffusion rows on a GPU.
- **Results, subject 0, R^2 (uncorrected / CT-corrected data):** diffusion with the oracle update 0.994 / 0.888, with a perfect panel; CT-guided diffusion with the calibrated operator 0.026 / 0.044 (map correlation 0.37 / 0.57); the Gaussian MAP with the calibrated operator 0.155 / 0.421. The 0.668 of the previous entry was partly an artefact of the miscalibrated operator under a scale-free score.
- **Diagnosis of the dim operator** (scratch scripts, subject 0; the operator rebuilt through the CT-derived medium with three absorption maps and compared with the true `op_skull_das`, true over predicted gain):
  - exported (the CT prior's Aubry 2003 law, 1.3 to 51 dB/(cm MHz^1.1)): +19.8 dB, the predicted operator dimmer;
  - the true skull's law (Aubry 2022 fit, 3.0 to 24 dB/(cm MHz^1.1)) on the CT's HU: -5.7 dB, the predicted operator now brighter;
  - the true absorption map on the CT's geometry: -13.9 dB;
  - the true medium: 0.0 dB and an exact match (a check of the rebuild).
  The shape error (relative error 0.96 after one gain, row correlation 0.39 to 0.42) does not change with absorption. Split of the remaining gap at 2 MHz, two-way power, CT geometry with the true absorption against the truth: focusing coherence of the homogeneous beamformer +11.5 dB (the CT skull aberrates less), interface transmission +6.4 dB (the CT's blurred edges reflect less), spreading +3.1 dB, grazing window -3.9 dB. Removing the X-ray-invisible sound speed (`hidden_c`, rms 260 m/s in the skull) from the true medium recovers 10.1 dB of the coherence. So: the 20 dB is the choice of absorption law in the CT prior (a documented choice, not a bug in the conversion); with the right law the CT skull is too kind, because CT cannot see `hidden_c` (by design, D-002), the main source of the aberration it misses, and blurs the interfaces; and the truth's law on the CT's HU over-absorbs (by about 17 dB at 2 MHz, thicker CT bone and porosity error), which partly cancels the two.
- **Evals:** E-DATA-014 (new), **passing**: with the truth's absorption law the CT-derived medium's mean blood signal is +0.40 dB from the truth's (threshold 5 dB, fixed before the run); with the CT prior's nominal law it is -24.2 dB (diagnostic). Caveat: the pass is partly a cancellation. The truth's law on the CT's HU over-absorbs and the CT skull aberrates and reflects too little (above); the mean level agrees while the operator's shape does not. The mean over brain voxels weights all voxels equally, unlike the least-squares gain of the rebuild (-5.7 dB), which the brightest pixels dominate. The registry gains the rows of E-DATA-014 and of E-FUS-026 to E-FUS-036 (from their recorded results); the other rows keep the statuses of the last clean verification run, whose result files this checkout does not hold.
- **Files:** `src/neurosim/recon/{metrics.py,control3d.py,volume_inverse.py,volume_dps.py,diffusion.py,unet.py}`, `scripts/{recon3d_control.py,recon3d_dps.py,plot_recon3d.py,export_operators3d.py}`, `scripts/adroit/{recon3d_dps.slurm,prior3d.slurm,README.md}`, `evals/data/test_e_data_014_ct_transmission_3d.py`, `tests/unit/recon/{test_metrics.py,test_volume_inverse.py,test_diffusion.py}`, `evals/REGISTRY.md`, `ROADMAP.md`.

### 2026-12-03 — CT-guided reconstruction in the noise-free control (D-033)
- **What:**
  - `scripts/export_operators3d.py` exports one subject's true operators, noise floors, CT-predicted operators and truth.
  - `recon.control3d` loads that export. It also puts images and operators in units of each voxel's noise floor (`Subject.problem`, the runs' blood-to-noise scale).
  - `recon.volume_inverse` holds the linear methods: Tikhonov with a GCV strength, non-negative FISTA, the Gaussian prior from training volumes, its exact MAP, and the evidence choice of the noise level.
  - `recon.volume_dps` is 3D diffusion posterior sampling.
  - New scripts: `make_prior3d_dataset.py` and `train_prior3d.py` (`dims=3` in `recon.unet`, with device support in `recon.diffusion`/`recon.train`), `recon3d_control.py`, `recon3d_dps.py`, `plot_recon3d.py`, and `adroit/prior3d.slurm`.
- **Fixes found on the way:**
  - The U-Net's timestep embedding was always built on the CPU, so it failed on any GPU. It is now built on the input's device.
  - The 3D nearest-upsample backward has no deterministic GPU kernel, and training runs deterministic (D-004). `recon.unet.upsample2` is a broadcast with the same values (checked equal in 2D and 3D) and a deterministic backward, so existing 2D checkpoints are unchanged.
  - The first linear runs used raw power. In those units the CT-corrected series' noise floor spans 7 decades (4e-10 to 1e-2), so its raw-power baseline scored 0.018 against 0.447 in blood-to-noise units. All methods now work in noise-floor units, and their "as beamformed" rows reproduce D-032's control exactly (0.317 / 0.447 / 0.840 / 0.985).
- **Prior:**
  - Training data: 1200 training and 100 held-out heads (seeds from 10000), 4 response strengths each, 17^3 voxels.
  - Run: 12000 steps on an Adroit A100 in 12.5 min.
  - Held-out x0 error at the low-noise level was 0.0044 at step 9000 and 0.0052 at step 12000: mild overfitting, and the averaged weights are used.
  - Unguided samples have mean blood volume 0.0187, against 0.0193 in the held-out heads (`outputs/recon3d/prior_samples.png`).
- **Results, subject 0, reconstruction R^2 (uncorrected data / CT-corrected data):**
  - As beamformed: 0.317 / 0.447.
  - Oracle with the true operator, Tikhonov or Gaussian MAP: 0.999-1.000 / 1.000 (prediction (a): met).
  - CT-guided Tikhonov (GCV): 0.009 / 0.350; the same non-negative: 0.109 / 0.402. Even the strength tuned on the truth peaks at 0.342 / 0.419. Prediction (b) **failed**: the CT-predicted operator differs from the true one by 100 % in Frobenius norm (relative error 0.999), and inverting it does not beat the images as beamformed.
  - Gaussian-prior MAP with the CT-predicted operator: **0.668 / 0.591** with the noise level of the D-033 rule. With the evidence rule (chosen after the first results) it is 0.546 / 0.555. Sensitivity to the noise level, for information: 0.602-0.685 / 0.555-0.665 over 0.1-10 times the D-033 level. Nearly insensitive to the number of components (20 to 400: 0.656-0.667).
  - Ablations: the prior mean alone scores 0.000. Without the CT (the no-skull operator with one gain fitted to the data) it scores 0.319, the same as the images. The gain therefore needs both the prior and the CT's operator. Prediction (c), learned prior > CT-guided Tikhonov: met.
  - Figure: `outputs/recon3d/seed0/methods.png`. The Gaussian MAP puts the change at the right depth but spreads it along the whole cortical band and adds a negative band below it.
- **Evals:** none yet; these are methods on one subject, not physics claims. Unit tests: `tests/unit/recon/test_volume_inverse.py` (Tikhonov against the normal equations, scale invariance, GCV ordering, non-negativity, Gaussian prior fit, MAP against the closed form, evidence against the Gaussian density and recovery of the noise level).
- **Files:** `src/neurosim/recon/{control3d.py,volume_inverse.py,volume_dps.py,unet.py,diffusion.py,train.py}`, `scripts/{export_operators3d.py,make_prior3d_dataset.py,train_prior3d.py,recon3d_control.py,recon3d_dps.py,plot_recon3d.py}`, `scripts/adroit/prior3d.slurm`, `tests/unit/recon/test_volume_inverse.py`, `ROADMAP.md`.

### 2026-12-03 — Positive control (D-032): no measurement noise
- **What:** `LabParams.measurement_noise` (off: each image its expected value), `recon.volume_metrics.control_series` and `volume_run_metrics(..., series=)`, `scripts/decode_sim3d.py --control`, and a "measurement noise" switch in the page's noise lab.
- **Result on the demo subject (seed 0), predictions written before the run:** continuous decoding R^2 = 1.000 for the no-skull reference (prediction > 0.99: met), and also for every through-the-skull series; reconstruction R^2: no-skull reference 0.985 (below 1, as predicted: the system's blur costs 1.5 %), ideal correction 0.840, CT-corrected 0.447, uncorrected 0.317, the ground truth 1.000. Without noise the skull's dimming costs the decoder nothing; its blur and displacement cost the image 15 % (ideal correction) to 68 % (uncorrected) of the true pattern. Task/rest accuracy is 0.70 and CNR 1.17 for every series, the ground truth's own values (the label ceiling). The page's JavaScript gives the same reconstruction R^2 to three decimals, a check of the page's model against the Python reference. All 8 subjects are being re-run on Adroit with the lab data (`outputs/sim3d_lab`) for the control on every subject.
- **Evals:** none (a control of the scoring pipeline, not a physics claim). Unit test: without measurement noise a linear decoder recovers the response (R^2 > 0.99).
- **Files:** `src/neurosim/data/noise_lab.py`, `src/neurosim/recon/volume_metrics.py`, `src/neurosim/viewer/{scene3d.py,scene3d.html}`, `scripts/decode_sim3d.py`, `tests/unit/data/test_noise_lab.py`, `ROADMAP.md`.

### 2026-12-03 — Noise lab (D-031): live tuning of every measurement factor, physics factors as config
- **What:**
  - `data/noise_lab.py`: `spontaneous_patterns` (three smooth random fields from the new stream `spontaneous_fluctuations`), `blood_patterns`, `sensor_bases` (the operator applied to each), `LabParams` (typed, documented, defaults = the run) and `lab_draw`, the reference model of the page's lab (module docstring). `fus.acquire.draw_power_doppler` is the noise draw of `statistical_power_doppler`, split out so both use it (same draws in the same order; the run's results do not change).
  - Runs save the bases (`lab/...` in `run3d.h5`); `viewer.scene3d.noise_lab_payload` puts them in the page with the sliders, their ranges and their descriptions.
  - The page: a "Noise lab" section with grouped sliders (measurement, brain response, physiology, motion), "redraw the noise" and "reset to the run", live decoding R^2 and reconstruction R^2 of all five series, and the activated region's time course; the model in JavaScript (seeded generator, gamma by Marsaglia and Tsang 2000, the noncentral chi-square as a shifted normal squared plus a central chi-square, trilinear motion, PCA by the Gram matrix and Jacobi eigenvectors).
  - New 3D config settings: `center_frequency` and `probe` (position, two tilts; `data.volume.probe_frame`, `matrix_transducer`); `fus.config.default_matrix_transducer` takes the operating frequency and keeps the probe's geometry. `configs/sim3d_demo.yaml` lists every noise and environment setting, commented at its default.
- **A correction while checking it:** the first version had one "frames per image" slider up to 16 times, which let an image use 6.4 s of frames at one image per second and gave faster frames new blood looks. It is now two settings: acquisition time per image (both noise and blood looks, at most the time between images, so at most 2.5 times) and frame rate (noise frames only, up to 5 times, the most 9 transmits allow at 30 mm); `lab_draw` refuses an acquisition longer than the time between images.
- **Seen on the demo subject (seed 0), decoding R^2 uncorrected / CT / ideal / no skull:** as run 0.04 / 0.12 / 0.01 / 0.06; with 1 s acquisition and 5 times the frame rate 0.14 / 0.17 / 0.21 / 0.25; adding a 5-image trailing average 0.81 / 0.87 / 0.91 / 0.88; then +20 dB SNR changes little (speckle, not electronic noise, is left); a stronger response (0.4) 0.90 / 0.94 / 0.95 / 0.91. Reconstruction R^2 stays at most 0.06 in every case: averaging rescues the decoder, which pools all voxels, much more than the voxel-by-voxel image.
- **Evals:** none (no new physics claim; the noise model is the statistical tier's, covered by E-FUS-022 and E-FUS-035). Unit tests: `tests/unit/data/test_noise_lab.py` (patterns, exact bases, defaults give the run's ground truth, negligible noise gives the expected image, motion moves the view and not the truth, delay and trailing average, acquisition limited by the image interval, frame rate does not change speckle).
- **Files:** `src/neurosim/data/{noise_lab.py,volume.py}`, `src/neurosim/fus/{acquire.py,config.py}`, `src/neurosim/common/seeding.py`, `src/neurosim/viewer/{scene3d.py,scene3d.html}`, `scripts/run_sim3d.py`, `configs/sim3d_demo.yaml`, `tests/unit/data/test_noise_lab.py`, `ROADMAP.md`.

### 2026-12-03 — Scores against the ground truth (D-030): continuous decoding R^2 and image reconstruction R^2
- **What:** `recon.metrics.response_r2` (cross-validated PCA + least-squares prediction of the true response a(t) from single images; pooled held-out R^2) and `recon.metrics.reconstruction_r2` (change from rest of each image against the true change from rest inside the brain, one gain and offset fitted on the training images of each fold; pooled held-out R^2). The PCA step is shared with the task/rest decoder (`_pca_scores`). `recon.volume_metrics` reports both first; `scripts/decode_sim3d.py` prints them.
- **Results, the 8 subjects of 2 Dec rescored** (no new simulation; mean ± sd over subjects): continuous decoding R^2: ground truth 1.000, no-skull reference 0.046 ± 0.041, ideal correction 0.019 ± 0.054, CT-corrected -0.004 ± 0.069, uncorrected -0.015 ± 0.021. Image reconstruction R^2: ground truth 1.000, all four sensor series 0.001 to 0.003. The ceiling is now clean (1, not 0.70), and the skull ordering appears in the decoding score, but single images explain almost nothing of the true change: about 0.3 % of the pattern even without a skull. This quantifies the speckle limit (1.2 to 2.1 independent looks per image, change log of 3 Dec): the per-image speckle variance, not the skull and not the labels, now dominates every score. Saved as `outputs/sim3d_seeds/decoding_v2.json` (not in the repository).
- **Evals:** none. Unit tests: on synthetic volumes the ground truth scores 1 on both, a clear signal scores well above pure noise, which scores about 0. 873 unit tests pass.
- **Files:** `src/neurosim/recon/{metrics.py,volume_metrics.py}`, `scripts/decode_sim3d.py`, `tests/unit/recon/test_volume_metrics.py`, `ROADMAP.md`.

### 2026-12-03 — The 3D page: a model slice of the subject, a three-stage overview, and a "change from rest" mode
- **What:**
  - **"How the simulator models this subject"** (new page section): the three stages (build the subject, sense it through the skull, make the dataset) as cards, each item pointing to where it shows on the slice; and a slice of the real model along the imaging plane (the probe's y = 0 plane), 32 mm wide by 31 mm deep at 0.2 mm (`viewer.scene3d.model_slice`). Layers: tissues (with each tissue's depth range on the probe axis), sound speed, CT numbers, baseline blood volume, task activation. Overlays: the first-arrival wavefronts every 2 us with the skull and without it (sampled from the 3D arrival fields), the probe's elements, the gel gap and the imaging cube. A hover readout gives every model value at a point and the skull's arrival-time shift there (for example -872 ns in the diploë on the probe axis of seed 0).
  - **"Change from rest, over time"** (new projection mode, now the default): each image minus the mean rest image. The user asked why the ground-truth projections did not change with time: the default mode was the activation map, one fixed picture, and in the raw images the task's rise (up to 20 % in the patch) is hidden by the rest of the blood and by maximum projections. In the new mode the ground truth lights up inside the outline during each task block and is dark at rest.
  - `scripts/run_sim3d.py --rebuild-scene` rebuilds the whole page of a saved run without simulating the imaging again: the head is regenerated from the run's seed, the CT read from the bundle, the wavefronts and the slice recomputed (37 s for the demo). The scene and imaging parts of the page are built by one function each (`scene_payload`, `imaging_from_bundle`), shared by the run and both rebuild paths.
- **Evals:** none (display only). Unit test: the model slice puts gel at the top and brain below, and the arrival times are finite only inside the wave grid. 872 unit tests pass.
- **Files:** `src/neurosim/viewer/{scene3d.py,scene3d.html}`, `scripts/run_sim3d.py`, `tests/unit/viewer/test_scene3d.py`, `ROADMAP.md`.

### 2026-12-03 — Reframe around BCI decoding (D-029); the five image series renamed with their roles
- **What:**
  - `data.types`: the series are named for what they are in a non-invasive ultrasound BCI and carry their role in a decoding dataset. Ground truth (true blood volume): label source and ceiling. Through the skull, uncorrected: decoder input, what a wearable sees. Through the skull, CT-corrected: decoder input with a practical fix. Through the skull, ideal correction: upper bound, simulation only. No-skull reference: like a cranioplasty window. New `TRUTH`, `TRUTH_TITLE`, `TRUTH_ROLE`, `TRUTH_DESCRIPTION`, `BEAMFORMER_ROLES`; titles and descriptions rewritten. `recon.volume_metrics`, both viewers and `scripts/plot_run.py` read them from there (`plot_run.py` and `viewer.html` had their own copies of two titles; removed).
  - The 3D page: titled "a simulated non-invasive ultrasound BCI", with a header that says what it shows, the imaging section titled "what the decoder sees", a sixth guide step on decoding, and each series' role as a badge on its projection row and its 3D panel.
  - README: a section on the current framing and a table of the five series.
- **Results so far, in this language** (8 subjects, change log of 2 Dec): single-image decoding is 0.50 to 0.58 for every decoder input and for the no-skull reference, against a ground-truth ceiling of 0.70. The ceiling is low because 30 % of images are labelled by the task clock while the blood response lags by about 3 s and outlasts each block by about 8 s (15 task images under 25 % of the peak response, 21 rest images above it); and each image holds only 1.2 to 2.1 independent speckle looks (median voxel), so a 10 % blood change is buried at any single voxel. The skull ordering is as expected in CBV correlation (uncorrected 0.04, CT 0.17, ideal 0.34, no skull 0.48).
- **Evals:** none (names and documentation). Figures already in `results/` keep their old labels until they are redrawn.
- **Files:** `src/neurosim/data/types.py`, `src/neurosim/recon/volume_metrics.py`, `src/neurosim/viewer/{scene3d.py,scene3d.html,export.py,viewer.html}`, `scripts/plot_run.py`, `README.md`, `ROADMAP.md`.

### 2026-12-03 — Simulator page: the 3D view stays at the top
- **What:** the side-by-side view of the five imaging series no longer moves the only 3D canvas into the imaging section, which had left an empty box where the head view belongs (and was the default). The 3D view now always sits at the top and shows the whole head by default; a switch above it ("whole head" / "five imaging series side by side"), with the voxel threshold beside it, changes what it draws, and a button in the imaging section switches to the side-by-side view and scrolls to it. Also fixed: the side-by-side labels showed over the head view (their CSS display overrode the `hidden` attribute), and the grid caption overlapped the first panel.
- **Evals:** none (display only).
- **Files:** `src/neurosim/viewer/scene3d.html`, `ROADMAP.md`.

### 2026-12-02 — E-FUS-031 built and passing on an Adroit GPU; images in units of the noise floor; a 3D task-decoding baseline over several heads
- **E-FUS-031, passing** (`evals/fus/test_e_fus_031_bent_ray3d_kwave_amplitude.py`; next steps item 2 decided by the user: build it, run it on a GPU). The 3D bent-ray amplitude against the first arrival of a 3D k-Wave solution (reciprocal: source at the target, sensors at element points; ratio to the same run in water), through a flat and a 10-degree tilted bone-like slab (2500 m/s, 1900 kg/m^3, 12 mm), 0.25 to 0.75 MHz on a 0.3 mm grid (7.6e6 points), straight-line angles up to 50 degrees and four azimuths. Threshold < 2 dB, fixed before any run (as E-FUS-025). Result: max 0.60 dB (flat 0.16 dB over 25 pairs, rms 0.08; tilted 0.60 dB over 49 pairs, rms 0.21); every pair counted (none tapered as grazing). Each k-Wave run took about 45 s on an A100 MIG slice (k-Wave's Python solver with CuPy), the eval 14 min. A reduced copy run on the Mac first only to check the plumbing (0.6 dB at 7 pairs) did not change the set-up.
  - `KWaveConfig.device` ("cpu" or "gpu"; numerical), `fullwave_solver.simulate` brings a CuPy result to the host; optional dependency `gpu = ["cupy-cuda13x==14.2.0"]`; `scripts/adroit/eval_gpu.slurm` runs one eval file on a GPU.
- **The bright voxels of the CT-corrected images, diagnosed.** Each beamformer divides its image by its model's response to a unit scatterer (`fus.beamform3d`). At the edge voxels of the cube the CT skull model predicts about a tenth of the median amplitude (about half its elements below 0.01, tapered as post-critical; 18.6 % of all CT-model element-node pairs are), so that division multiplies the voxel's blood signal and its electronic noise alike, by up to 1e5 in power. The signal-to-noise ratio is not affected; only the scale is, and a per-series colour scale was dominated by a few such voxels. Fix: images are shown and scored as `data.volume.blood_to_noise` = (PD - floor) / floor, which cancels each beamformer's gain exactly and puts the four on one physical scale (blood power over noise power per voxel). Used by the page, the time courses and the decoding metrics. Why the CT model's transmission collapses there (the CT skull is slower than the true one, up to 2707 m/s against 3440 m/s) is not yet explained: open item.
- **Decoding baseline:** `recon/volume_metrics.py` scores every series of a 3D run with the 2D experiment's metrics, on volumes: PCA + LDA decoding (Norman et al. 2021), the matched-filter decoder, activation Dice, activation CNR and CBV correlation (`recon.config.MetricsConfig` defaults), on folds from the new seed stream `decoding_folds` (appended to `common.seeding.STREAMS`). `scripts/decode_sim3d.py` pools many runs (per-run values, mean and standard deviation, provenance). Run bundles now store `brain_mask`.
- **On Adroit:** `scripts/adroit/sim3d_seeds.slurm` (one 3D run per array task, the task id as the seed, 32 cores) and `decode_sim3d.slurm` (the pooled table, after the array). The `ct.simulate` workers need an import-safe main script (documented).
- **Evals:** E-FUS-031 added (passing). Unit tests: `tests/unit/recon/test_volume_metrics.py` (a strong task signal is decoded and located, noise is not; folds are reproducible; summary). 871 unit tests pass.
- **Files:** `evals/fus/test_e_fus_031_bent_ray3d_kwave_amplitude.py`, `src/neurosim/fus/backends/{config.py,fullwave_solver.py}`, `src/neurosim/ct/simulate.py`, `src/neurosim/common/seeding.py`, `src/neurosim/data/volume.py`, `src/neurosim/recon/volume_metrics.py`, `src/neurosim/viewer/{scene3d.py,scene3d.html}`, `scripts/{run_sim3d.py,decode_sim3d.py}`, `scripts/adroit/{eval_gpu.slurm,sim3d_seeds.slurm,decode_sim3d.slurm}`, `pyproject.toml`, `tests/unit/recon/test_volume_metrics.py`, `ROADMAP.md`.

### 2026-12-02 — Run on Princeton Adroit: environment, job scripts and a how-to
- **What:** `scripts/adroit/` holds `env.sh` (conda environment on scratch, caches, numba and BLAS threads from the Slurm allocation), `unit_tests.slurm` (CPU node), `gpu_check.slurm` (PyTorch on one GPU) and `README.md` (connecting, copying the code with rsync, running jobs, copying results back). On Adroit: the working tree copied to `/scratch/network/is1893/neuro-proj` and a Python 3.11 conda environment with `pip install -e ".[recon,dev]"` (torch 2.15.0 with CUDA 13.2) in `/scratch/network/is1893/conda_envs/neurosim`.
- **Why:** the GPU nodes are for the heavy work still open (training the diffusion prior, the 3D k-Wave eval E-FUS-031, finer acoustic grids, dataset sweeps); this Mac keeps the interactive simulator.
- **Checked:** all 868 unit tests pass on an Adroit CPU node (8 cores, 2 min 33 s), and PyTorch computes on a GPU (an A100 MIG slice 3g.20gb: an 8192-cube float32 matrix product at 7.0 TFLOP/s, TF32 off).
- **Evals:** none.
- **Files:** `scripts/adroit/{env.sh,unit_tests.slurm,gpu_check.slurm,README.md}`, `ROADMAP.md`.

### 2026-12-02 — Whole-head 3D CT in the simulator (D-028)
- **What:**
  - `ct.simulate.simulate_ct_fractions` / `simulate_ct` take `n_workers`: the slices are scanned in a process pool (`_scan_slice` per slice). Whole head at 1 mm (182 x 228 x 205): about 11.5 s per slice, so 39 min serial and a few minutes on 15 processes; the parallel scan equals the serial one bit for bit (unit test).
  - `data.volume.whole_head_ct` scans the whole head; `ct_volume_medium` interpolates it at the medium nodes (replacing the slab scan of D-027).
  - `scripts/run_sim3d.py --workers` (default: every core) and the bundle's `ct_hu`.
  - The page: the "skull from CT" surface now covers the whole head, and a new section shows the CT in axial, coronal and sagittal slices with sliders, click-to-move crosshairs, bone / soft-tissue / full windows, an HU readout and the probe and imaging cube marked (`viewer.scene3d.ct_payload`, 8 bits over -1000 to 2000 HU, a step of 11.8 HU).
- **Demo run** (`configs/sim3d_demo.yaml`, seed 0): the whole-head CT took 6 min on 15 processes; the run 22 min in all (the rest slower than the 10.5 min of the slab version, with another job sharing the cores), 8.8 GB peak memory footprint, a 25 MB page (the CT adds about 11 MB). Activated-region peak changes as before within 0.4 points (CT-corrected +18.0 %).
- **Evals:** none added or affected (the CT model is unchanged; E-CT evals cover it). Unit tests: the parallel scan equals the serial one; `ct_volume_medium` reads the CT at the right nodes and refuses a box outside it.
- **Files:** `src/neurosim/ct/simulate.py`, `src/neurosim/data/volume.py`, `src/neurosim/viewer/{scene3d.py,scene3d.html}`, `scripts/run_sim3d.py`, `tests/unit/ct/test_simulate.py`, `tests/unit/data/test_volume.py`, `ROADMAP.md`.

### 2026-12-02 — Make the 3D imaging section of the simulator page self-explanatory
- **What:** the imaging section of `viewer/scene3d.html` explains what it shows and ties it to the 3D view.
  - **A guide:** a diagram of the probe, the skull and the imaging cube with its axes and the three projection directions, and five numbered steps (transmit, receive, focus, power Doppler, activity) that quote the run's own numbers (transmits, tilt, frame rate, frames, elements, cube size and depth).
  - **Two modes:** "one image over time" (as before), and "activation map": per voxel, the mean task image minus the mean rest image, so that where each beamformer puts the activity can be read at a glance. The map is the default.
  - **Labelled projections:** each column names its view, how it is seen ("as the probe sees it", "looking along y; probe at the top") and its axes with their ranges in mm; the true activated region (activation above half its peak) is outlined on every panel; each row has a colour scale, a one-sentence description of what the beamformer stands for (`data.types.BEAMFORMER_DESCRIPTIONS`), and a task/rest badge; hovering reads out the voxel position and value.
  - **Linked to the 3D view:** the imaging cube is outlined in the 3D view (a layer of its own), clicking a row shows it as the voxel cloud and highlights it and its time course, and two camera presets line the 3D view up with the "side" projection (into the cut) and the "from above" projection (the probe, scalp and skull hidden; Reset view shows them again).
  - **In 3D, side by side (the default):** the 3D canvas moves into the imaging section and draws one panel per series (true CBV and the four beamformers), each the series as a voxel cloud in the head with the imaging cube, the brain and the true activated region, all sharing one camera. The mode and the image slider apply to every panel, and a threshold slider (default 35 % of each series' scale) hides the faint voxels. Unchecking it returns the canvas to the head view at the top. On the demo run this shows at a glance that the clean image's activity sits on the true activated region, the uncorrected image's beside it, and the CT-corrected image's as a few isolated voxels.
- **Supporting changes:** `viewer.scene3d.imaging_payload` adds the activation, the voxel axes and the cube's corners; `data.volume.activation_courses` takes arrays, so the page can be rebuilt from a saved run: `scripts/run_sim3d.py --page-only` (seconds instead of a 10 min simulation).
- **Seen on the demo run:** the true CBV's activation map is a clear band 15 to 18 mm deep inside the outline; the uncorrected image's map is displaced; the per-voxel maps of the corrected and clean images are dominated by speckle, although their regional time courses follow the task (they average many voxels). The map is the mean over 120 images of single-look speckle, so this is expected at this ensemble; to revisit with the scatterer tier.
- **Evals:** none (display only). 866 unit tests pass.
- **Files:** `src/neurosim/viewer/{scene3d.html,scene3d.py}`, `src/neurosim/data/{volume.py,types.py}`, `scripts/run_sim3d.py`, `ROADMAP.md`.

### 2026-12-02 — Visual 3D simulator of the full setup: 3D run (D-027), 3D CT prior and noise, faster 3D kernels, imaging in the 3D page
- **What:**
  - `data/volume.py`: one 3D run, head -> default probe frame -> true, skull-removed and CT-derived volume media -> three bent-ray banks -> beamformer and dense power Doppler operator per beamformer key -> noise floor and independent-frame counts -> CBV and statistical power Doppler series. Config `VolumeRunConfig` (typed, validated), `configs/sim3d_demo.yaml`.
  - `scripts/run_sim3d.py`: runs it, saves `run3d.h5` (series, noise floors, frame counts, provenance) and writes the visual page `sim3d.html` with `payload.json`.
  - The page (`viewer/scene3d.html`, now "neurosim 3D simulator") adds the CT-derived skull surface and an imaging section: the true CBV and the four beamformers' power Doppler volumes over the task, with play and scrub, maximum projections along each axis, the chosen series as a voxel cloud inside the 3D view, and the activated region's time course. `viewer/scene3d.py`: `ct_skull_surface`, `imaging_payload`.
- **Shared, not copied:**
  - `data.ct_prior.ct_medium_maps` builds the CT-derived maps of a plane or a volume; `ct_plane_medium` uses it.
  - `fus.noise.noise_variance_for_power` turns a nominal echo into a noise variance for 2D and 3D; `nominal_blood_echo_power_3d` is the 3D nominal echo.
  - `data.trials.statistical_images` (was `_statistical_images`) takes the cell size, so the 3D series reuse it.
  - `data.timecourse.regional_change` sums over as many axes as the weights have.
  - `viewer.export.SERIES_COLORS` is shared by both viewers.
- **Speed** (the bottlenecks found on the way):
  - `fus.reference3d.reference_greens_3d`: the uniform-frequency route is a numba kernel, parallel over elements. 4913 points x 1024 elements x 100 frequencies: 5.2 s, about 5.5 times faster; equal to the numpy route to 1e-15.
  - `fus.operators3d`: the medium's factors are computed per frequency chunk (one frequency at a time had forced the slow non-uniform route), and a support box that reaches every source makes the whole grid one tile. Dense 4913 x 4913 operator: 326 s -> 52 s; beamformer 70 s -> 20 s.
- **Demo run** (`configs/sim3d_demo.yaml`, seed 0, M5 Pro): 10.5 min in all (three ray banks about 6 min, four operators about 1.5 min each, the page 23 s), 7.8 GB maximum resident memory and an 8.5 GB peak memory footprint, a 13.8 MB page. Peak change of the activated region over the task: true CBV +10 %; power Doppler +20 % clean, +15 % true-model corrected, +18 % CT-corrected, +15 % uncorrected (noise floor removed). Not yet understood: the CT-corrected volume is dominated by a few very bright voxels, which suggests the CT model's unit response is near zero there and its normalisation blows up; open item.
- **Evals:** none added or affected. Unit tests: `tests/unit/data/test_volume.py` (grids, sequence, CT maps of a volume, the 3D nominal echo scales with the ROI volume, regional change of volumes); `test_chain3d.py` checks the one-tile operator against synthesis plus beamforming. 866 unit tests pass.
- **Files:** `src/neurosim/data/{volume.py,ct_prior.py,trials.py,timecourse.py}`, `src/neurosim/fus/{reference3d.py,operators3d.py,noise.py}`, `src/neurosim/viewer/{scene3d.py,scene3d.html,export.py}`, `scripts/run_sim3d.py`, `configs/sim3d_demo.yaml`, `tests/unit/data/test_volume.py`, `tests/unit/fus/test_chain3d.py`, `ROADMAP.md`.

### 2026-11-26 — Interactive 3D scene: the whole generated head, the matrix probe on its scalp and the transmitted wavefront, with and without the skull
- **What:**
  - `viewer/scene3d.py`: the head's surfaces (scalp, outer and inner skull surface, brain) as the zero levels of its signed-distance fields over the whole head volume, the activated region, the probe's elements as squares, and the first-arrival wavefronts of a 0-degree plane wave from the 3D eikonal solver on a probe-frame box, through the real head and through the paired clean medium (`remove_skull`). Every mesh is in the head frame, so the probe sits on the scalp and the wave under it. Isosurfaces by naive surface nets. Display only: no amplitudes or echoes.
  - `viewer/scene3d.html`: a self-contained WebGL 2 page (no external libraries) with orbit and zoom, layer toggles, a cut-away along a plane parallel to the imaging plane with an offset slider (the skull is seen in section, between its outer and inner surfaces), a wavefront time slider with play, all times at once, with skull / skull removed / both, and the skull delay along the array axis.
  - `scripts/export_scene3d.py`: generates the head from a config and seed, puts the probe at the default pose (`default_frame`), samples the wave box under it and writes the page. It prints the head's and the eikonal's cost first and refuses a wave box that leaves the head volume. Provenance (config, config hash, seed, commit) is shown on the page.
  - `configs/head_full.yaml`: the whole head at 1 mm (region `full`), for the scene.
- **Fixes found while checking it** (the module had been written but never run end to end):
  - `build_scene3d_payload` crashed: mesh indices are `uint32`, which `viewer.export.encode_array` refused. `encode_array` now also takes `uint32`.
  - `surface_nets` wound every triangle inwards, against its docstring (signed volume of a sphere of radius 10: -4141 against +4189). The flip condition was inverted; the quad's winding is now derived in the comment.
  - `remove_skull` and the other skull switches are typed for any `MediumMaps` (plane or volume) with a type variable; they already worked on both.
  - An unused `dataclasses.replace` import exported through `__all__` was removed.
- **Shared, not copied:** `viewer.export.render_html` takes the template path, so both pages use one embedding function. Colours come from `common/palette.py`; the clean wavefront is violet and the activated region the top of the magnitude ramp, so neither is mistaken for the scalp (blue) or the skull wavefront (orange).
- **Scale:** the whole head at 1 mm is about 8.8e6 voxels, 1.2 GiB and 11 s by the generator's own estimate. The wave needs two eikonal solves for 1024 elements at about 0.21 µs per node per source (D-025). The default box (30 x 30 x 60 mm at 0.5 mm, 4.5e5 nodes) is estimated at 3.2 min and took 7.2 min with the unit tests running alongside; a 1 mm box of `head_small.yaml` (26 x 26 x 45 mm) took 22 s.
- **Evals:** none added or affected (display only; the eikonal is covered by E-FUS-026 to E-FUS-028). Unit tests: `tests/unit/viewer/test_scene3d.py` (sphere mesh closed, on the sphere to 0.1 voxel, outward winding and volume within 3 %; empty surface; plane-wave arrival equal to the nearest-element distance over c in a homogeneous medium; element squares on the array face with the element size; on the small test head, the payload decodes to valid meshes inside the head volume, is JSON-serialisable, and its skull delay is zero above the skull and negative below it) and `uint32` in the encoding round trip. 859 unit tests pass.
- **Files:** `src/neurosim/viewer/{scene3d.py,scene3d.html,export.py}`, `src/neurosim/head/ablations.py`, `scripts/export_scene3d.py`, `configs/head_full.yaml`, `pyproject.toml` (package data), `tests/unit/viewer/{test_scene3d.py,test_export.py}`, `ROADMAP.md`.

### 2026-11-26 — 3D imaging chain: synthesis, beamforming, sparse operator, 3D resolution and speckle (D-024 step 5); evals E-FUS-033 to E-FUS-035
- **What:**
  - `fus/greens3d.py`: the medium's transfer function at arbitrary points from a `RayBank`, with the ray parameters (not the complex `B`) interpolated trilinearly, times the 3D reference Green's function.
  - `fus/synthesis3d.py`: channel spectra of point scatterers (`VolumeScatterers`, new in `fus/types.py`).
  - `fus/beamform3d.py`: delay-and-sum with a 2D receive aperture (whole matrix or a square of side `z / f_number`, separable window). `Beamformer3D` keeps only its normalisation and rebuilds the weights per frequency chunk; frames are beamformed together.
  - `fus/operators3d.py`: the sparse point-spread operator (`scipy.sparse` CSR) with a support box (`OperatorSupportConfig` in `fus/config.py`), assembled per frequency with two matrix products per 4 x 4 x 4 tile.
  - `fus/resolution.py` and `fus/speckle.py`: one set of functions with the number of dimensions as a parameter (3D weighting `P(f) f^-1`; separable lateral and elevation lengths, `transverse_correlation_lengths_3d`; `transmit_sine_aperture` per axis over the distinct tilts); `cell_flow_correlation_3d`; `flow_correlation` takes one length per velocity component. `pd_operator` and `pixel_independent_frames` accept sparse operators.
  - **Shared with 2D, not copied:** `synthesis.transmit_delays` is `r_e . u_a / c` for both arrays (`firing_phasors` serves both), and `window.round_trip_span` / `check_time_window` take plane and volume grids. The 2D power Doppler operator, flow correlation, independent-frame counts, firing delays and window span of `configs/fus_small.yaml` are bit-identical to the previous commit; the 2D imaging evals were not re-run.
  - `scripts/plot_3d_preview.py`: a static preview of the 3D chain (point targets in water and through a slab, with and without correction).
- **Why:** step 5 of Phase 6.
- **Evals** (thresholds fixed before the runs):
  - **E-FUS-035, passing.** Statistical against scatterer tier in 3D (8 x 8 matrix, 300 realisations): mean error 0.003, variance error 0.020, pixel rms 0.80.
  - **E-FUS-033, failing.** Water PSF of the 32 x 32 matrix at 30 mm against paraxial diffraction theory: transverse widths +13.1 % (single) and +11.5 % (compounded), axial -1.9 %; budget 10 %. Diagnosis in next steps item 4.
  - **E-FUS-034, failing.** Energy kept by the default support box: 0.866 in water, 0.017 through the slab uncorrected (image displaced 3.5 mm), 0.830 corrected; budget 0.99. Next steps item 3. Its set-up was changed once before it produced a value: 48 frequencies were refused by the time-window check, now 96.
- **Unit tests:** 852 pass (13 new in `tests/unit/fus/test_chain3d.py`; `test_speckle.py` passes the lengths as a tuple).
- **Files:** `src/neurosim/fus/{greens3d.py,synthesis3d.py,beamform3d.py,operators3d.py,synthesis.py,window.py,resolution.py,speckle.py,operators.py,config.py,types.py}`, `scripts/plot_3d_preview.py`, `evals/fus/test_e_fus_03{3,4,5}_*.py`, `tests/unit/fus/{test_chain3d.py,test_speckle.py}`, `docs/ARCHITECTURE.md`, `ROADMAP.md`

### 2026-11-26 — 3D ray integrals and the ray-parameter bank (D-024 step 4, D-026); evals E-FUS-029, E-FUS-030, E-FUS-036
- **What:**
  - `fus/backends/bent_ray3d.py`: `volume_maps`, `trace_bent_rays3d` (one eikonal batch: solve, then trace every ray back along `-grad T` in a numba kernel parallel over field points) and `bent_ray3d_bank`, which solves the elements in batches, keeps three float32 values per element and ROI node and returns a `RayBank`. The tracer is the 2D one ported per ray: same step, capture, forced closure, midpoint integrands, median filter, lagged tangential slowness and grazing window. Spreading per D-026.
  - `fus/types.RayBank`: delay residual, amplitude W S T and alpha0 path integral (float32, `(n_elements, nx, ny, nz)`), `spectra(freqs, elements)` and `homogeneous` (the analytic backend).
  - `fus/backends/phantoms.slab_volume`: a flat or tilted slab in a `VolumeMedium`. `geometry.inside_volume` and `check_volume_geometry`.
  - **Shared with 2D, not copied:** `bent_ray_paths.layer_normals` now works in 2D and 3D (principal eigenvector of the structure tensor from `numpy.linalg.eigh`, components along the array axes; the 2D caller reverses them to (x, z)). The interface coefficient is one compiled scalar function, `flux_transmission_squared`, called by the 3D kernel and wrapped as a NumPy ufunc for the 2D tracer. The 2D bank on a curved, textured slab (16 elements, 1 to 3 MHz) is bit-identical to the previous commit. `fullwave_solver.simulate` and `pml_sizes` accept 3D grids (no 3D run yet).
  - `BentRayConfig` docs: `max_sweeps` and `max_batch_bytes` in 3D.
- **Why:** step 4 of Phase 6. The transport-equation spreading of the plan failed its prototype (D-026).
- **Evals:**
  - **E-FUS-029, passing.** Homogeneous water and an absorbing 1560 m/s medium: the rebuilt bank equals `exp(i 2 pi f (r/c - r/c_ref)) exp(-alpha r)` with unit amplitude. Max |B - B_analytic| 1.7e-5 (threshold 1e-3), 5 x 5 matrix, 1 mm ROI 4 to 30 mm, 1 to 3 MHz. The planned E-FUS-032 ("the ray-parameter bank rebuilds the per-frequency bank exactly") is merged here: against the float64 formula it would compare the code with itself, so that part is a unit test.
  - **E-FUS-030, passing.** Flat 6.5 mm slab at 2500 and 2800 m/s with cortical-bone density, 13 element positions, 3 targets, against the amplitude of layered ray theory (exact ray parameter, tube cross-section by central differences, `1 - R^2` per interface). Max 0.16 dB, rms 0.03 dB over the 78 pairs at least 20 degrees from grazing (threshold 0.5 dB); 0.20 dB at 0.5 mm.
  - **E-FUS-036, failing** (new; the tilted-slab path-integral eval of the previous next steps). Traced travel time below the 15-degree tilted slab of E-FUS-027 against Fermat in 3D: max 0.085 period at 2 MHz (threshold 1/14 = 0.071), rms 0.048; 0.15 at 0.5 mm; grid value 0.079. Diagnosis in next steps item 1: the voxelised staircase, not the ray. Threshold unchanged.
  - **E-FUS-031, not built:** cost over the eval budget (next steps item 2).
  - Re-run unchanged after the refactor: E-FUS-001, 023, 024, 025, 026, 028 pass.
- **Cost, measured on the M5 Pro (15 threads):** eikonal 0.27 µs per node and element, tracer 6.3 ns per ray sample, layer normals 0.45 s per 1.2e6 nodes. Demo bank (1024 elements, 5.2e6 nodes, 19 000 ROI nodes): about 24 min eikonal and 20 s tracing at 16 elements per batch (next steps item 3), an estimated 2.5 GB peak.
- **Unit tests:** 839 pass (11 new in `tests/unit/fus/backends/test_bent_ray3d.py`, one in `test_fullwave_solver.py`; the layer-normal tests read the new component order).
- **Files:** `src/neurosim/fus/backends/{bent_ray3d.py,bent_ray_paths.py,geometry.py,phantoms.py,fullwave_solver.py,config.py}`, `src/neurosim/fus/types.py`, `evals/fus/test_e_fus_0{29,30,36}_*.py`, `tests/unit/fus/backends/{test_bent_ray3d.py,test_bent_ray_paths.py,test_fullwave_solver.py}`, `docs/ARCHITECTURE.md`, `ROADMAP.md`

### 2026-11-25 — 3D eikonal solver (numba), timing gate, evals E-FUS-026 to E-FUS-028 (D-024 step 3, D-025)
- **What:** `fus/backends/eikonal3d.py` solves `|grad T| = 1/c` on a `Grid3D` for a batch of point sources.
  - Same factored method as the 2D solver: excess over `s0 r`, plane sweeps in six directions.
  - Each node is updated from the 3 x 3 patch behind it as the minimum over the patch's edges and triangular faces, all in closed form.
  - Neighbour values get the same `grad T0` correction as in 2D.
  - It is a numba kernel, parallel over sources (D-025), and returns `EikonalField3D` with `excess_time` of shape `(n_sources, nx, ny, nz)`.
- **Timing gate:** 11.3 µs per node per source in numpy against about 0.21 µs in numba (15 threads, slab case, 150 sources, 19 sweeps), identical to 3e-12 ns. Projected demo eikonal: about 30 min. The user chose numba.
- **Evals:**
  - **E-FUS-026, passing.** Linear gradient 1540 m/s + 20 1/s z against the closed-form curved-ray time (Cerveny 2001, eq. 3.8.23). Max error 5.9e-5 period, 0.03 ns, at 0.25 mm. Observed order 0.87.
    - This replaces the planned "r/c in water", which the factored solver satisfies by construction.
  - **E-FUS-027, failing.** 3D against 2D grid values on media uniform in y. Flat 2800 m/s slab: 4.3e-4 period. 15-degree tilted 2500 m/s slab: 0.053 period, against a 1/100 budget.
    - The premise that the 3D scheme restricted to a plane equals the 2D scheme was wrong: sweeps along y add update stencils that 2D does not have, so the two first-order errors differ.
    - Against the exact Fermat time below the tilted slab both are equally accurate (2D max 0.081 / rms 0.037 period, 3D max 0.081 / rms 0.039, 600 points, 5 sources). Both grid values exceed lambda/14 there.
    - Left failing, threshold unchanged; next steps item 1.
  - **E-FUS-028, passing.** Flat slab (2500 and 2800 m/s), 13 matrix element positions mostly offset in elevation, on-axis and off-axis targets at 30 mm, against the 3D Fermat path checked with vector Snell. Max 0.026 period at 0.25 mm (0.053 at 0.5 mm). Observed order 1.00.
- **Not done in this commit:** `evals/REGISTRY.md` is not regenerated (next steps item 6).
- **Unit tests:** 828 pass.
- **Files:** `src/neurosim/fus/backends/eikonal3d.py`, `evals/fus/test_e_fus_02{6,7,8}_*.py`, `pyproject.toml` (numba), `ROADMAP.md`

### 2026-11-25 — 3D core geometry: probe frame, volume medium, matrix array, two-tilt transmits, 3D reference Green's function (D-024, step 2)
- **What:**
  - `common.grid.ProbeFrame` (lateral, elevation = depth x lateral, depth; right-handed, validated), with `frame_to_world` and `frame_points`. `ProbeFrame.from_plane` and `frame.plane()` tie a frame to the 2D plane of the same pose.
  - `head.types.MediumMaps`, the maps now shared by `PlaneMedium` and the new `VolumeMedium` (a `Grid3D` in a probe frame, velocity `(3, nx, ny, nz)`). `PlaneMedium`'s fields are unchanged; only their declaration moved to the base.
  - `head.plane._sample_maps`, one sampler for any head-frame points. `sample_plane` (unchanged behaviour) and the new `sample_frame` are thin wrappers. `default_frame` is the frame of the `default_plane` pose.
  - `fus.types.MatrixTransducer` (square elements, numbered x fastest) and `element_positions()` on both transducers.
  - `PlaneWaveSequence.elevation_angles_deg` (default none, so every 2D sequence is unchanged) and `directions()`.
  - `fus.reference3d.reference_greens_3d`: `exp(ikr)/(4 pi r)` (Morse & Ingard 1968, eq. 7.1.10) averaged over n_sub^2 points per element, with the phase advanced by multiplication across uniform frequencies.
- **Checks** (unit tests, not evals: they test code against itself or closed forms):
  - the central elevation slice of `sample_frame` equals `sample_plane` bit for bit on every map, and its x and z velocity components equal the plane's;
  - `frame_points` at y = 0 equal `plane_points`;
  - a left-handed frame is rejected;
  - a one-point element gives the spherical wave to 1e-12;
  - the frequency recurrence matches direct exponentials to 1e-10;
  - transmit directions are unit vectors and reduce to the 2D angles without elevation tilts.
  - 828 unit tests pass (2D suite unchanged).
- **Evals:** none yet; E-FUS-026 onwards start with the eikonal solver.
- **Files:** `src/neurosim/common/grid.py`, `src/neurosim/head/{types.py,plane.py}`, `src/neurosim/fus/{types.py,reference3d.py}`, `tests/unit/common/test_grid.py`, `tests/unit/head/test_plane.py`, `tests/unit/fus/test_reference3d.py`, `ROADMAP.md`

### 2026-11-25 — Plan the move to 3D ultrasound (D-024, Phase 6); update the architecture contracts
- **What:** Recorded decision D-024 (ultrasound in 3D with a 32 x 32 matrix probe; the user chose the probe and a simulator-first scope) and the Phase 6 milestones. Updated `docs/ARCHITECTURE.md` before any code, as it requires:
  - the probe frame, whose `y = 0` plane is the 2D imaging plane, so 2D and 3D runs of one pose are comparable;
  - `ProbeFrame` and `frame_points`; `VolumeMedium`, sharing its maps with `PlaneMedium`; one sampler, `sample_frame`, wrapped by `sample_plane`;
  - the 3D reference Green's function; the matrix transducer and two-tilt plane waves (reducing to the 2D sequence when the elevation tilt is 0);
  - the ray-parameter bank; transport-equation spreading; the 3D eikonal; sparse operators; 3D speckle;
  - `build_volume_scene`, a thick CT slab, and the scale of 3D runs.
- **Why:** the user asked for the ultrasound itself in 3D. The code map behind the plan found no conceptual blocker, only the four storage and physics choices listed in D-024.
- **Evals planned** (claims fixed now, thresholds set when each is written, before it runs):
  - E-FUS-026: the 3D eikonal is r/c in water.
  - E-FUS-027: on a y-invariant medium, the 3D mid-plane times equal the 2D solver's.
  - E-FUS-028: travel time through a flat slab for an element offset in elevation matches Snell.
  - E-FUS-029: amplitude falls as 1/r in water.
  - E-FUS-030: amplitude through a flat slab matches point-source spreading in layered media.
  - E-FUS-031: bent-ray matches 3D k-Wave on a small low-frequency slab.
  - E-FUS-032: the ray-parameter bank rebuilds the per-frequency bank exactly.
  - E-FUS-033: water PSF widths match diffraction theory for the 2D aperture.
  - E-FUS-034: the sparse operator keeps at least 99 % of the dense energy.
  - E-FUS-035: the statistical tier matches the scatterer tier in 3D.
  - E-DATA-012: a homogenised flat slab removes the aberration delay spread in 3D.
  - E-DATA-013: 3D determinism and seed-stream isolation.
- **Files:** `ROADMAP.md`, `docs/ARCHITECTURE.md`

### 2026-11-25 — Add the interactive viewer; share palette, time-course helpers and beamformer titles
- **What:** `scripts/export_viewer.py` packs one saved run (`run_pipeline.py --save-media`) into a self-contained HTML page (`src/neurosim/viewer/export.py` builds the payload, `src/neurosim/viewer/viewer.html` draws it; no external libraries). The page has three sections:
  - the 3D head in three slices with sliders and click-to-move, every head map with units and a hover readout, and the imaging plane and fUS patch drawn as projected outlines;
  - the imaging plane: true and CT-derived sound speed, simulated CT, tissue;
  - the four beamformers' power Doppler next to the true CBV over time, with play, a trailing average over 1 to 40 images, per-panel 99th-percentile scales, the correlation with the true CBV inside the brain, and the activated region's time course.
- **Head check:** the 3D head is not stored in a run, so the export regenerates it from the run's config and seed, cuts it with the pipeline's own `sample_plane`, and requires the stored plane medium's labels, porosity and baseline CBV to match exactly (`plane_mismatches`). These three fields are the ones the skull-effect switches never change. On the demo run the match is exact; a wrong seed differs on 36 480 of 234 840 pixels. An earlier label-agreement threshold was dropped because it depended on resolution: 0.981 for the right head at 0.5 mm, but 0.877 at 2 mm.
- **Encoding:** arrays are gzip + base64 with a fixed gzip header time, so the output is byte-identical for identical input. Head and plane maps are stored at 8 bits, so the display error is at most (max − min)/510; the page states the bound. Power Doppler stays float32.
- **Duplication removed:**
  - `common/palette.py` now holds the colours that `plot_head.py`, `plot_run.py` and `plot_experiment.py` each defined.
  - `data/timecourse.py` holds `regional_change`, `task_blocks` and `rest_images`, moved out of `plot_run.py`.
  - `data/types.BEAMFORMER_TITLES` holds the beamformer titles.
  - `common/config.parse_yaml` parses YAML text, and `load_yaml` now uses it.
  - Both re-rendered demo figures are pixel-identical to before the refactor.
- **Local run notes:** on this Mac (Apple M5 Pro, numpy 2.2.6 with Accelerate) numpy prints "divide by zero / overflow / invalid value encountered in matmul" warnings. They are spurious: a plain matmul of random normals triggers them, its result equals `einsum` exactly, and every array of a generated head is finite. The demo run reproduces the committed `results/figures/demo_run_seed0.png` except the CT-corrected column, whose single brightest pixel (the column's scale) differs. Not yet explained; open item.
- **Evals:** none added or affected (display only). Unit tests: `tests/unit/viewer/test_export.py` (encoding round trip and determinism, quantisation bound, plane outline corners, payload escaping) and an `export_viewer` smoke test, including refusal of a wrong head, in `tests/unit/data/test_pipeline_scripts.py`. 816 unit tests pass.
- **Files:** `scripts/export_viewer.py`, `src/neurosim/viewer/{__init__.py,export.py,viewer.html}`, `src/neurosim/common/{palette.py,config.py}`, `src/neurosim/data/{timecourse.py,types.py}`, `scripts/plot_{head,run,experiment}.py`, `pyproject.toml` (package data), `tests/unit/viewer/test_export.py`, `tests/unit/data/test_pipeline_scripts.py`, `README.md`, `ROADMAP.md`.

### 2026-11-18 — Add `results/`: figures, result tables, trained prior and a summary for the write-up
- **What:** Added a tracked `results/` folder, since everything the scripts produce goes to the git-ignored `outputs/`. It holds five figures (a generated head, one end-to-end demo run, the second-design experiment, the first-design experiment, prior samples against held-out images), the result tables and per-scene data of both experiments (`results.md`, `results.json`, `examples.npz`, `run.log`), the trained diffusion prior (`prior.pt`, 15.7 MB, with its training log), and `results/README.md`: a summary of what was built, the main results with numbers, findings about the physics, limits and caveats, the nine failing evals, provenance of every item and how to reproduce it. The head figure and the demo-run figure were regenerated with the current code (commit `adea41d`, seed 0). README: the demo command now includes `--save-media`, which `plot_run.py` needs, and points to `results/`.
- **Why:** The write-up will be done by someone who was not part of the build and needs the plots and the analysis in the repository.
- **Notes:** The prior is committed because its training stopped on a wall-time limit, so its step count cannot be reproduced from the config alone. The 3.8 GB dataset is not committed. The first-design results were produced on the earlier, optimistic data and are labelled as superseded. The second-design experiment was run from a tree with uncommitted changes that were later committed as `30057ea`; it has not been repeated in full from a clean commit.
- **Files:** `results/**`, `README.md`, `ROADMAP.md`.
- **Evals affected:** none.

### 2026-11-17 — Second full verification from a clean commit; registry regenerated
- **What:** Ran every unit test and every eval from the clean commit `30057ea` (one BLAS thread, Linux, Python 3.11) and regenerated `evals/REGISTRY.md`. All 72 stored eval results are stamped with that commit, with no `-dirty` suffix.
- **Results:** Unit tests: 808 passed. Evals: 63 passing, 9 failing, 0 not built. Failing and left failing: E-DATA-002 (CT bone label too thick), E-DATA-005 (no-skull activation time course under realistic speckle), E-DATA-007 (aberration switch), E-FUS-021 (straight rays against refracted arrivals; the `ray` backend's limit, superseded in production by `bent_ray`), E-RECON-001 (denoiser against the Wiener filter), E-RECON-008 (first-design calibration), E-RECON-011 (fixed-path shortcut), E-RECON-013 and E-RECON-014 (focus criterion and calibration identifiability). Changed since the first verification: E-FUS-022 now passes; E-DATA-005 now fails; E-FUS-023 to 025 and E-RECON-012 and 015 are new and pass; E-RECON-011, 013 and 014 are new and fail.
- **Not verified:** nothing has been run on Windows or macOS, at more than one thread, or at full resolution. `outputs/experiment_v2` was produced from a tree with uncommitted changes (stamped `ef4eb6f-dirty`) on a dataset generated at `c046eed`; a two-scene re-run with the final code reproduced scenes 0 and 1 exactly.
- **Files:** `evals/REGISTRY.md`, `ROADMAP.md`.

### 2026-11-17 — Second design for the uncertain skull: CT model in medium space, calibrated by re-beamforming (D-023)
- **What:** `recon.skull_model` builds a family of skull media from the scene's CT image (HU-map constants plus 16 cosine lateral modes of extra slowness in bone). The bent rays are traced once through the nominal CT medium with path-length histograms over CT number and lateral position (`fus.backends.bent_ray_paths.PathBins`, an optional addition that leaves existing results bit-identical), so travel times of any member follow from Fermat's principle without re-tracing. `recon.rebeamform` builds beamformer weights of a member in torch from factors exported by `fus.operators.weight_factors`. `recon.scanner` emulates re-beamforming of the recorded channel data and is the only reconstruction module allowed to read ground truth (enforced by `tests/unit/recon/test_truth_boundary.py`). `recon.focus` maximises the mean ratio of time-averaged blood power to the beamformer's noise floor by staged L-BFGS from the nominal CT member; the calibrated member is then re-traced once with the real backend. `recon.medium_recon` reconstructs the rest mean and the task mean (gamma deconvolution, DPS) with the model's own operator. `recon.decoding` adds a cross-validated matched-filter decoder. `recon.medium_experiment` and `scripts/run_experiment.py --design medium` (now the default) run the comparison; `--design screen` runs the first design. Both experiments now record a method with non-finite output as failed for that scene instead of crashing.
- **Why:** The first design could not represent the skull (per-element phase screen, operator error 0.985), its blind calibration did not improve the CT delays, and per-image posterior sampling is the wrong estimator when one image is a single speckle look (D-022).
- **Results (demo sweep, 8 scenes x 120 images, seed 0, 44.8 minutes, 2.1 GiB; correlation of the reconstructed resting CBV map with the truth):** uncorrected 0.07; CT delays 0.44 beamformed, 0.45 deconvolved, 0.47 DPS; **calibrated 0.61, 0.65, 0.66**; true delays 0.72, 0.78, 0.79; true delays and amplitudes 0.79, 0.91, 0.89; no skull 0.90; prior-only control 0.10. Calibration improved all 8 scenes and closes about 60 % of the gap between the CT delays and the true delays; it nearly reaches the true-delay result in 6 scenes and gains little in scenes 6 and 7. The model's travel-time error falls from 197 to 115 ns rms (focusing part 159 to 77 ns); the family's best possible fit leaves 71 ns. Signal-to-floor rises 1.3 to 2.1 times.
- **What did not work:** (1) **Function.** Activation-map correlation is 0.09 to 0.17 for every row and decoding is at chance for every row, including the no-skull image (0.52). These metrics have no power on this dataset, so nothing can be said about recovering task activity. (2) **Calibration safety.** The criterion is a brightness, not a coherence: it also rises when a model steers pixels toward where the skull transmits better or blood is brighter. On small test scenes whose true sensitivity varies by one to two decades it is not maximal at the true model, and calibration makes the travel-time error worse (E-RECON-013 and 014 failing). (3) **Amplitudes.** The bent-ray CT bank's amplitudes predict a sensitivity wrong by 1.2 decades rms over the brain; the CT-normalised image correlates −0.01 with the truth. The cause is not found; the model is used for delays only. (4) The fixed-path shortcut exceeds lambda/14 for two of six prior draws (E-RECON-011 failing).
- **Caveats on the positive result:** it rests on one dataset; calibration defaults and the delays-only decision were made looking at scene 0 of that dataset; the criterion uses the expected (speckle-free) time-averaged image; frame counts are oracle values; calibration pixels come from the true brain mask; the amplitude match assumes the simulator's own mean CBV; the DPS and deconvolution rows use the true noise level.
- **Found in the first design:** on the regenerated dataset its calibration returned a NaN screen (line-search overflow in the common-amplitude update, then `np.argmin` selecting the NaN candidate), which crashed the old experiment; selection now uses `np.nanargmin`. The old experiment has not been re-run end to end on the new data.
- **Files:** `src/neurosim/recon/{skull_model,rebeamform,scanner,focus,medium_recon,medium_experiment,decoding,family_scene,config,metrics,experiment,calibrate,forward}.py`, `src/neurosim/fus/operators.py`, `src/neurosim/fus/backends/{bent_ray,bent_ray_paths}.py`, `scripts/{run,plot}_experiment.py`, `configs/recon_{default,small}.yaml`, `tests/unit/recon/*`, `evals/recon/test_e_recon_011..015_*.py`, `README.md`.
- **Evals added:** E-RECON-011 fixed-path travel times against re-tracing (**failing**: 0.084 period against 1/14; the bar was chosen before the run, but three trial draws had been seen). E-RECON-012 torch weights against `psf_operator` (2.4e-7, passing). E-RECON-013 criterion maximal at the true member (**failing**: margin −0.109). E-RECON-014 identifiability without mismatch (**failing**: median ratio 2.71, maximum 5.46, against < 0.5 and < 1.0). E-RECON-015 matched-filter decoder against the analytic accuracy (passing). E-RECON-008 stays failing as the record of the first design. Unit tests: 176 passing in `tests/unit/recon`.

### 2026-11-17 — E-DATA-011 follows the correction-model backend
- **What:** E-DATA-011 asserted that the true-skull beamforming model under the `kwave` backend is a straight-ray bank; since D-021 it is a `bent_ray` bank, so the eval stopped at that guard. Changed the guard and the wording of the claim and reference; the bar (0.15 µs) is unchanged.
- **Why:** The eval's subject (the pipeline's correction model against the full-wave bank) changed with D-021.
- **Result (to be confirmed by the clean re-run):** passing at 0.135 µs. Note that this is closer to the bar than the 0.083 µs measured with straight rays on the same toy scene (8 elements, 0.5 MHz): a first-arrival delay and the phase-slope delay of a full-wave field are not the same quantity when later arrivals carry energy.
- **Files:** `evals/data/test_e_data_011_full_wave_pipeline.py`.

### 2026-11-17 — The scene carries the CT image of the plane
- **What:** `Scene` gained two optional fields, `ct_hu` (the CT image of the imaging plane in Hounsfield units on the fine acoustic grid) and `medium_grid`; `build_scene` fills them, `save_run` / `load_run` store them, and `Scene.meta` now records the absorption exponent, the bone threshold and the correction-model backend settings. Synthetic scenes leave them empty.
- **Why:** The CT is measured data. Until now a `Scene` held only the Green's bank derived from the CT with one fixed HU mapping, so a reconstruction could not build skull models with other mapping constants, which is what the README's "CT-derived skull model whose HU mapping constants are randomized" requires.
- **Files:** `src/neurosim/data/{types,scene,io}.py`, `tests/unit/data/test_run_io.py`.
- **Evals affected:** none in claim; E-DATA-003 (bundle determinism) is re-run with the full suite.

### 2026-11-17 — Make `bent_ray` and derived speckle the production settings (D-021, D-022)
- **What:** `data.scene` now builds the CT-derived bank and the true-skull model with the data's own backend (`bent_ray` when the data backend is `kwave`), instead of always using straight rays. `configs/run_demo.yaml`, `configs/run_default.yaml` and `configs/sweep_demo.yaml` use `backend: bent_ray`; the demo run and demo sweep acquire 120 images at 1 s intervals instead of 60 and 40. `run_small` and `sweep_small` keep `ray` for speed. Added D-021 and D-022. Updated `docs/ARCHITECTURE.md` (backend table, statistical tier, `Scene` fields), the `GreensBank.backend` docstring, and two stale doc strings. Reworded three stale phrases in the E-FUS-022 decorator ("n_frames as the default configuration assigns", "the two speeds", "both speeds"); its bar and numbers are unchanged.
- **Why:** The two fixes are only useful if the pipeline uses them. More images per scene because, with realistic speckle, single images carry little information (D-022).
- **Cost:** the demo run is now estimated at 270 s and 1.31 GiB (was about 200 s).
- **Files:** `src/neurosim/data/{scene,config}.py`, `src/neurosim/fus/types.py`, `src/neurosim/recon/config.py`, `configs/{run_demo,run_default,sweep_demo}.yaml`, `docs/ARCHITECTURE.md`, `evals/fus/test_e_fus_022_statistical_speckle_variance.py`, `tests/unit/data/test_configs.py`, `ROADMAP.md`.
- **Evals affected:** E-DATA-008 and E-DATA-011 run through the changed code path and are re-run with the full suite at the end.

### 2026-11-17 — Speckle statistics of the statistical tier derived from blood motion (D-018)
- **What:** Added `fus/resolution.py` (speckle correlation lengths of the resolution cell from diffraction theory) and `fus/speckle.py` (independent frames of a pixel from the field correlation of moving blood: the complex Gaussian moment theorem, i.e. the discrete form of Goodman's degrees of freedom of integrated speckle, with power-weighted mixing of the source cells a pixel sees). `statistical_power_doppler` now draws the blood power from a gamma with the per-pixel blood count and adds frame-independent noise through a non-central chi-square draw (mean unchanged; variance b^2/N_b + (2bf + f^2)/N_n). `doppler.effective_frames = None` now means "derived"; a number forces one shape. `Scene.effective_frames` is a float32 array per beamformer key and `Scene.noise_frames` is new; older bundles are refused with a clear message. `recon.likelihood` uses a moment-matched gamma per pixel, and DPS, calibration and deconvolution use it.
- **Why:** D-018: every dataset had 14 to 81 times too little speckle variance.
- **Results:** E-FUS-022 passes with its claim and threshold numbers untouched (ratios 0.77 to 0.89 over five cases; bar 0.5 to 2). Demo scene, seed 0: the median number of independent blood frames per brain pixel is 1.2 (no skull) to 1.65 (uncorrected), maximum 8 to 9, against 200 assumed before. **A typical brain pixel in one image is essentially a single speckle realisation.**
- **Consequences:** **E-DATA-005 now fails and is left failing** (correlation of the no-skull activation time course with the truth 0.23 to 0.32 against 0.9): its threshold assumed 7 % pixel speckle; with about 90 % per pixel the 25-pixel region fluctuates about 18 % against a 5 % response. E-RECON-008 stays failing and is worse (median 1.27, maximum 7.05). All existing datasets and the experiment must be regenerated.
- **Changes to E-FUS-022 (disclosed):** the assumed value is now read from `fus.speckle.speckle_frames`, the function the pipeline uses; three cases were added (5 mm/s, and lateral and axial flow at 20 mm/s). The three added cases use non-re-entering blood paths (see the next item); the two original cases are unchanged and reproduce their old measured values exactly.
- **Found, not fixed:** (1) Default scatterer density is 4 to 6 per resolution cell (`fus_default`, `run_demo`), so scatterer-tier speckle variance carries a count term as large as the speckle itself; proposed `n_blood` = 24000. (2) Re-entrant blood paths make scatterer-tier speckle stop renewing for lateral flow (about 1.3 to 2.5 independent frames at any speed); this needs its own eval and a fix in `fus/scatterers.py`. Datasets are unaffected, since they use the statistical tier. (3) Not modelled: the spread of velocities inside one resolution cell (which would decorrelate diffuse microvascular blood faster, so the present counts are pessimistic for parenchyma), the clutter filter's removal of slow blood (optimistic), the skull's effect on the resolution cell, and the fact that the reconstruction is handed the true frame counts.
- **Files:** `src/neurosim/fus/{resolution,speckle,acquire,config}.py`, `src/neurosim/data/{types,scene,trials,io}.py`, `src/neurosim/recon/{likelihood,dps,calibrate,baselines,experiment,synthetic}.py`, `scripts/run_fus.py`, `evals/fus/test_e_fus_022_*.py`, `evals/recon/test_e_recon_{006,008,010}_*.py` (argument lookups only), unit tests under `tests/unit/{fus,data,recon}`.

### 2026-11-17 — Bent-ray (eikonal) Green's-bank backend (D-019)
- **What:** Added backend `bent_ray` behind `compute_bank` / `estimate_cost` (`BentRayConfig` nested in `BackendConfig`); `ray` is unchanged. Travel times come from a factored first-order eikonal solver in plain numpy (`fus/backends/eikonal.py`: batched line sweeps, one solve per element). The bank's delay is the slowness integral along the ray traced back through that field (`bent_ray_paths.py`). Amplitude is ray theory in a locally plane-layered medium (`bent_ray.py`): absorption along the refracted path, flux-normalised interface coefficients with the angle of incidence, spreading along the refracted ray, and a window that removes rays within 10° of grazing along the layers. `bank.meta` records the solver, grid spacing, post-critical fraction and a travel-time accuracy estimate.
- **Why:** D-019. Straight rays miss the refracted first arrival by up to 0.66 period at 2 MHz across the default aperture (E-FUS-021) and transmit at full amplitude beyond the critical angle.
- **Results:** Production case (128 elements, 35 x 33 ROI, 136 frequencies, 0.1 mm plane of the default head, seed 0): 36 to 39 s on one core, 354 MB peak, bit-identical across processes; `ray` takes 14 s. On that plane 15.3 % of element-point pairs are tapered as post-critical, and bent and straight travel times differ by 0.41 period rms at 2 MHz over the pairs that keep amplitude (0.155 period even within 5 mm of the axis, because first-arrival rays seek the fast inclusions of this skull model).
- **Decisions and limits:** No dependency added (scikit-fmm ships only Windows wheels; numba was not needed). First arrival only: later, possibly stronger arrivals are dropped, so the lit region of an element ends at an edge; this is the largest known error and errs toward lost aperture. No focusing by skull curvature or lateral heterogeneity. The grazing window is not covered by an eval. Validated against k-Wave only on homogeneous flat and curved slabs at 0.25 to 0.75 MHz, not on a textured skull or at 2 MHz. `layer_normal_scale`, `interface_contrast` and `grazing_taper_deg` are assumed, to verify. Refining the plane from 0.1 to 0.05 mm moves travel times by 11 ns rms (maximum 41 ns), for straight rays too: the pixelisation of the medium, not the solver.
- **Files:** `src/neurosim/fus/backends/{eikonal,bent_ray_paths,bent_ray,config,__init__}.py`, `tests/unit/fus/backends/test_{eikonal,bent_ray_paths,bent_ray,bent_ray_config}.py`, `evals/fus/test_e_fus_023..025_*.py`.
- **Evals added (all passing, thresholds fixed in advance):** E-FUS-023 bent-ray travel times against the Fermat reference of E-FUS-021 at 2500 and 2800 m/s (0.0063 period against 1/14). E-FUS-024 first-arrival phase against k-Wave through a flat and a curved bone-like slab up to 54° (0.129 rad rms against 0.449; straight rays 1.1 to 1.5 rad). E-FUS-025 first-arrival amplitude against k-Wave on the same media (1.23 dB against 2 dB; straight rays 11 to 12 dB off). A diagnostic bar written before the run was not met: 10 to 16° beyond the straight-line critical angle a plane slab still passes 0.29 to 0.39 of the normal-incidence amplitude (expected below 0.3); the bent-ray model reproduces that amplitude within 1.2 %. E-FUS-021 stays failing as the record of the straight-ray limit. Unit tests: 47 new.

### 2026-11-17 — Full verification from a clean commit; registry regenerated
- **What:** Ran every unit test and every eval from the clean commit `64aa39e` (one BLAS thread, Linux, Python 3.11) and regenerated `evals/REGISTRY.md` from the results. All 64 stored eval results are stamped with that commit, with no `-dirty` suffix.
- **Why:** The independent review found that the tracked registry listed 2 of 62 evals and that stored results named commits that did not contain their code.
- **Results:** Unit tests: 684 passed. Evals: 58 passing, 6 failing, 0 not built. Failing and left failing: E-DATA-002 (CT bone label about 0.9 mm too thick), E-DATA-007 (the aberration switch does not sharpen the point-spread function on every seed), E-FUS-021 (straight rays against refracted arrivals, D-019), E-FUS-022 (statistical speckle variance, D-018), E-RECON-001 (denoiser against the Wiener filter at high noise), E-RECON-008 (calibration identifiability).
- **Not verified:** nothing has been run on Windows or macOS, at more than one thread, or at full resolution (`configs/run_default.yaml` validates and estimates but has not been run). The experiment in `outputs/experiment` was produced before the review fixes, from a dirty tree, on datasets generated at earlier commits.
- **Files:** `evals/REGISTRY.md`, `ROADMAP.md`.

### 2026-11-17 — Update milestone checklists and add open items
- **What:** Ticked the Phase 1 to 5 checklist items that are built and have passing evals; left unticked, with a note, the items that are built but have a failing eval (noise ablation switches, paired dataset format, diffusion prior, uncertain-skull reconstruction). Added an "Open items" list of next steps in priority order.
- **Why:** CLAUDE.md section 3: do not report a feature as done until its evals pass, and open a ROADMAP item for everything still to verify.
- **Files:** `ROADMAP.md`.

### 2026-11-17 — Reconstruction and evaluation (Phase 5, second part)
- **What:** Added the inverse-problem stage of `neurosim.recon`. `fus.operators.operator_factors` exports the per-frequency factors of the point-spread operator so that a per-element phase screen enters as a diagonal scaling; `psf_operator` contracts the same factors (output unchanged), so there is one physics implementation. `recon.forward` assembles `A(phi)` and `H(phi) = |A|^2` in torch, differentiable in delays and log amplitudes. `recon.likelihood` holds the gamma speckle likelihood used by every method. `recon.dps` does diffusion posterior sampling through the prior's guidance hook. `recon.baselines` has the four raw power Doppler images and a gamma maximum-likelihood multiplicative deconvolution with no learned prior. `recon.calibrate` and `recon.gauge` calibrate the skull phase screen once per scene from the time-averaged image (the skull is static), with coarse-to-fine modes, best-of-N selection and explicit gauge handling. `recon.metrics` has decoding accuracy (PCA + LDA), activation Dice, CBV correlation, contrast-to-noise, coverage and delay error. `recon.experiment`, `scripts/run_experiment.py`, `scripts/plot_experiment.py`, `configs/recon_{default,small}.yaml` and `recon.synthetic` complete the stage.
- **Why:** README stage 3: known-skull and uncertain-skull reconstruction with baselines and metrics.
- **Results (demo sweep, 8 scenes x 40 trials, seed 0, 19.5 minutes; mean CBV correlation with the ground truth):** no-skull image 0.91; classical deconvolution with the true operator 0.71; DPS with the true operator 0.69; true-skull beamforming 0.60; CT-corrected beamforming 0.32; every method that models the skull as a phase screen 0.07 to 0.22; uncorrected image 0.05; prior-only control 0.04. In words: **the learned prior does not beat classical deconvolution; the uncertain-skull (main) case does not work yet; calibration does not improve the CT-derived delays (70 ns error against 69 ns).** Calibration does correct the CT screen's amplitude, which is 2 Np too low, in 6 of 8 scenes. Decoding accuracy is near chance for every method including the no-skull upper bound (0.67), so the decoding metric has little power on this dataset. The prior-only control is at chance, so there is no sign of hallucinated decodability. DPS posterior coverage is below nominal (0.40, 0.70, 0.83 at 0.5, 0.8, 0.9).
- **Why the main case fails:** the per-element phase screen does not represent the simulated skull. The operator built from the best-fit screen differs from the true operator by a relative error of 0.985, and its deviance per pixel with the true CBV is 144 against 1.0 for the true operator. A skull model with position-dependent amplitude, at least, appears necessary.
- **Caveats on these numbers:** they were produced on datasets with the optimistic speckle of D-018 and the straight-ray skull of D-019. The calibration defaults were changed twice after full runs on this same dataset, so this is a development result, not a held-out one. DPS rows are scored on the mean of 3 posterior samples per trial; the other rows on single images. Peak memory was 1.68 GB.
- **Limits:** The calibration is not BlindDPS as published (Gaussian prior on the screen, L-BFGS updates of a common amplitude and four smooth delay modes at three early reverse steps). `Scene` does not carry `source_refinement`, and the sub-cell source offsets are computed in both `data.scene` and `recon.forward` (a unit test checks they agree; they should be one function). Seeding is per scene and posterior sample, not per trial.
- **Files:** `src/neurosim/fus/operators.py`, `src/neurosim/recon/{forward,likelihood,baselines,dps,calibrate,gauge,metrics,experiment,config,synthetic}.py`, `scripts/{run,plot}_experiment.py`, `configs/recon_{default,small}.yaml`, `tests/unit/recon/*`, `evals/recon/test_e_recon_005..010_*.py`.
- **Evals added:** E-RECON-005 torch assembly against `psf_operator` (1.8e-7, passing). E-RECON-006 screen gradient against finite differences (passing). E-RECON-007 DPS on a Gaussian posterior (moves 1.33 of the analytic shift, the expected DPS overshoot; passing). **E-RECON-008 calibration identifiability without model mismatch: failing and left failing** (median delay-error ratio 1.19, maximum 2.33, against < 0.7 and < 1.0); its first run gave 1.56 and 5.27, after which a cap on the delay objective was added and tuned on other seeds, threshold unchanged. E-RECON-009 metric correctness (passing). E-RECON-010 reproducibility (passing). Unit tests: 51 new, 122 passing in `tests/unit/recon`.

### 2026-11-17 — Evals for two modelling limits found in review (both failing)
- **What:** Added E-FUS-021 and E-FUS-022; no source changes. E-FUS-021 compares the ray backend's one-way travel times across the default 128-element 2 MHz aperture with the analytic Fermat first arrival through a flat bone-like slab (6.5 mm at 2500 m/s, 7 mm below the array, target at 30 mm). E-FUS-022 compares the relative speckle variance of scatterer-tier power Doppler (blood only, 100 frames at 500 Hz) with the statistical tier's `1 / effective_frames`.
- **Why:** CLAUDE.md section 1: every claim gets a check, and a failing eval stays in the registry. These two limits (D-018, D-019) decide how far any result built on the datasets can be trusted.
- **Results:** **E-FUS-021 failing:** maximum error 0.664 period against the lambda/14 budget of 0.071; 39 % of the aperture (offsets up to 9.4 mm, f-number 1.59 or more) is within budget; the backend's own sampling error is at most 0.006 period, so the failure is the straight-ray model, not the numerics. **E-FUS-022 failing:** measured variance is 80.7 times the assumed value at 1 mm/s (1.24 independent frames, not 100) and 14.5 times at 20 mm/s (6.9 independent frames), against a bar of [0.5, 2].
- **Files:** `evals/fus/test_e_fus_021_ray_refraction_error.py`, `evals/fus/test_e_fus_022_statistical_speckle_variance.py`.

### 2026-11-17 — Fixes from an independent review
- **What:** An agent that had not written the code reviewed `common`, `head`, `fus`, `ct`, `data`, the scripts and the evals against CLAUDE.md. It found no sign, unit or geometry error in the physics it spot-checked. This entry applies its mechanical findings: (1) provenance now appends `-dirty` to the commit when tracked files have uncommitted changes, and returns "unknown" for an install that is not a checkout; (2) k-Wave banks no longer store wall time, so saved banks are byte-identical; (3) `ct` slab selection is now relative to the centre of the grid (`slab_z_from_center`), because the old head-frame interval selected no slice of a default box head, so the two default configs failed together; (4) `requires-python` is `>=3.11` (three pinned packages need it) and the unused scikit-image dependency is removed; (5) a resumed sweep regenerates bundles written by another commit unless `--keep-existing` is given, and the index records the commit per scene; (6) JSON, index and registry files are written with UTF-8 and LF line endings on every OS; (7) the eval results folder is resolved from `NEUROSIM_EVAL_RESULTS`, the checkout, or the working directory; (8) duplication removed (`RoiConfig` in a script, two identical tolerances, a byte-to-GiB factor typed in seven scripts, inline dB conversions, an unused `transmit_field`), and the bone threshold of the HU map is now a config value (`HuMappingConfig.bone_threshold_hu`, default 300); (9) the k-Wave worker pool uses an explicit `spawn` context with one BLAS thread per worker. Added D-018, D-019 and D-020 for the two modelling limits and the determinism scope the review identified; corrected `docs/ARCHITECTURE.md` where it disagreed with the code.
- **Why:** CLAUDE.md sections 1, 2 and 4. The review's most important bookkeeping finding: `evals/REGISTRY.md` in git listed 2 of 62 evals, and every stored eval result was stamped with a commit that did not contain the code that produced it, because each package was committed after its evals ran.
- **Not fixed, recorded instead:** the statistical tier's speckle (D-018) and the ray backend's missing refraction (D-019), each now with a failing eval. Review findings left open: several evals compare the code with itself and are closer to unit tests (E-HEAD-003, E-HEAD-006, E-FUS-011, E-FUS-013, the first half of E-FUS-016, E-DATA-005, E-DATA-008 with the ray backend); E-FUS-014, E-FUS-018 and E-DATA-009 would fail for the same reasons; E-DATA-001 passes at the edge of its band on three seeds while two of eight demo scenes fall below it; the `aberration` switch removes skull heterogeneity but not thickness-driven aberration, which explains E-DATA-007's failure; k-Wave absorption is checked only at y = 1.5 and 0.3 to 0.7 MHz; the absolute CT noise level has no eval; the CT-derived medium gives soft tissue about 1500 to 1535 m/s against a true brain of 1560 m/s, an error that is not separable from the skull-prior error in the corrected baselines.
- **Files:** `src/neurosim/common/{io,evalkit,units}.py`, `src/neurosim/ct/{config,simulate,acoustics}.py`, `src/neurosim/data/{config,ct_prior,sweep}.py`, `src/neurosim/fus/{screen,synthesis}.py`, `src/neurosim/fus/backends/fullwave.py`, `pyproject.toml`, `configs/ct_{default,small}.yaml`, eight scripts, the affected unit tests, six CT evals and E-DATA-002 (keyword renames only), `docs/ARCHITECTURE.md`, `README.md`.
- **Evals affected:** none changed in claim or threshold. All evals are re-run from a clean commit in the entry that regenerates the registry.

### 2026-11-17 — Pipeline, sweep driver and paired dataset (Phase 4)
- **What:** Added the rest of `neurosim.data`: `RunConfig` (one config, one seed, one run); `build_scene` (head, probe plane, fine medium grid, skull-effect switches, true, no-skull and CT-derived banks, four beamformers, power Doppler operators and noise floors, phase screens, CT R^2); `simulate_trials` (statistical and scatterer fidelity along the task design); `run`; `save_run` / `load_run` (one bundle per run); and the sweep driver (`SweepConfig`, `run_sweep`, `load_dataset`; scene i uses `tree.child(i)`, resumable, JSON index). Added `fus.screen.fit_phase_screen`; shared bank and plane-medium bundle I/O (`fus/io.py`, `head/io.py`) replacing the private formats in two scripts; `scripts/run_pipeline.py`, `scripts/make_dataset.py`, `scripts/plot_run.py`; configs `run_{default,demo,small}.yaml` and `sweep_{demo,small}.yaml`. `PhaseScreen` moved to `fus/types.py` so `fus` does not import `data`. README updated with status, setup and run commands. A demo run and an 8-scene demo dataset (40 images per scene, on the diffusion prior's 32 x 32 pixel grid) were generated into the git-ignored `outputs/`.
- **Why:** Phase 4, the Wednesday goal's "one config and one seed", and the `Scene` / `TrialSet` contract the reconstruction consumes.
- **What the skull does in this simulator (demo, seed 0, 2 MHz):** two-way loss 32.6 dB. The uncorrected image is displaced about 2 mm and blurred; its correlation with the no-skull image is 0.28, and the activation time course is mostly lost (r = 0.44, slope 0.20). Beamforming with the CT-derived skull gives 0.82 and r = 0.96; with the true skull model 0.92 and r = 0.96. On other scenes the CT correction is weaker (image correlation 0.26–0.76).
- **Decisions to confirm (see D-017):** the demo noise level is 20 dB, 30 dB above the `fus` default; at the default the transcranial blood signal sits about 35 dB under the noise floor at 2 MHz and there is nothing to reconstruct. `source_refinement` averages |A|^2 over 2 x 2 points per pixel, because one sample per 1 mm pixel overstates the clean signal 2.2 times. The "true-skull correction" baseline is a ray-model correction even with the k-Wave backend.
- **Limits:** The 2D model tilts the image spectrum by 1/f^4, so the effective centre frequency is about 1.7 MHz without a skull and 1.3 MHz through it, not 2 MHz. Bank interpolation from 1 mm ROI nodes has a 16 % rms error (shared by both fidelities and all models, so the data are self-consistent). Statistical speckle is independent between the three skull beamformers. `run_default` (estimated 24 minutes, 2 GiB) validates but has not been run. The k-Wave path through the pipeline is exercised only at toy scale. CT R^2 across the 8 demo scenes is 0.11–0.33; two scenes fall below the 23–53 % band. The demo sweep does not vary centre frequency or the effect switches. A demo scene bundle is 0.5 GB.
- **Files:** `src/neurosim/data/{config,scene,trials,pipeline,io,sweep,types}.py`, `src/neurosim/fus/{screen,io,types}.py`, `src/neurosim/head/io.py`, `scripts/{run_pipeline,make_dataset,plot_run,compute_bank,run_fus}.py`, the five configs, `tests/unit/data/*`, two script tests under `tests/unit/fus/`, `evals/data/test_e_data_003..011_*.py`, `README.md`.
- **Evals:** Passing: E-DATA-003 run determinism across processes; 004 end-to-end stream isolation (41 quantities); 005 clean activation recovery (r at least 0.98); 006 attenuation switch (within 2.7 dB of the independently computed loss); 008 correction ordering; 009 tier agreement through a skull (within 2.2 %); 010 sweep reproducibility; 011 full-wave against ray phase screens inside the pipeline. **E-DATA-007 failing and left failing:** homogenising the skull does not sharpen the uncorrected point-spread function on every seed (area ratios 0.97, 1.33, 1.29 against a bar of > 1 on every seed); the low-order part of the heterogeneity appears to cancel some of the layer's defocus on seed 0 (not proven). **Honest notes on three passing evals:** E-DATA-006 first failed because its reference used the wrong band weighting (the bar and the simulator were not changed); E-DATA-009 first failed with 24 realisations (its sampling error had been underestimated; the bar was kept and the realisations increased); E-DATA-011's bar was written after a trial run had been seen. Unit tests: 67 new.

### 2026-11-17 — Fast path checked against full-wave scattering (Phase 2)
- **What:** Added E-FUS-019 and E-FUS-020. E-FUS-019 puts a weak scatterer (one grid node, sound speed +5 %) into the k-Wave simulation behind an absorbing bone-like slab of varying thickness, takes the difference of the two `static_fmc` matrices as the full-wave scattered field, and compares its element-pair pattern with the fast-path prediction `G(r_s, i) G(r_s, j)` from the bank of the unperturbed medium. E-FUS-020 checks the absolute size of such an echo against the first Born term, in a phantom where the array face and the scatterer differ in density.
- **Why:** ROADMAP Phase 2 "Fast path ... check against the full simulation on a small case"; the `static_fmc` normalisation had no eval against an independent reference.
- **Results (both passing, thresholds fixed in advance):** E-FUS-019 correlation at least 0.999997 at every frequency (threshold 0.999) and worst pair phase error 7.5e-4 rad (threshold 0.1 rad); the homogeneous Green's function gives only 0.13–0.84, so the test sees the slab. E-FUS-020 amplitude within 0.95 % of the Born value (threshold 5 %).
- **Limits and findings:** (1) For a single node the product form holds at any strength, so the Born error appears only in the amplitude (1.8 % at 5 % contrast, 12 % at 50 %); mutual scattering between several scatterers is not covered by an eval. (2) The k-Wave recording window is the one-way time plus `reverberation_tail`, so `static_fmc` silently omits any echo arriving later; with the default 20 µs tail an echo from the ROI fits only to roughly 25–30 mm depth, and the tail-level warning does not fire. Skull echoes are unaffected. (3) The synthesis uses frequency-flat monopole scatterers; a physical compressibility scatterer scatters as k^2, so the frequency dependence of blood backscatter is not modelled.
- **Files:** `evals/fus/test_e_fus_019_born_fast_path.py`, `evals/fus/test_e_fus_020_scattered_amplitude.py`. No source changes.

### 2026-11-17 — Diffusion prior on clean CBV images (Phase 5, first part)
- **What:** Added the generative prior of `neurosim.recon`: `cbv_images` (training images drawn from the head model only: CBV sampled on a 32 x 32 grid of 1 mm pixels, 12–43 mm deep, several planes per head, half rest and half active, split by head); `transform` (invertible, differentiable log map between CBV and model space); `unet` (time-conditioned U-Net, 1.95 M parameters); `diffusion` (cosine schedule, v-prediction, Tweedie estimate, ancestral and DDIM samplers with a per-step guidance hook); `seeding` (the single torch seeding helper, on the `diffusion_training` and `recon_sampling` streams); `train` (AdamW, EMA, held-out loss logging, optional wall-time limit); `checkpoint`; `scripts/make_prior_dataset.py`, `scripts/train_prior.py`, `configs/prior_default.yaml`, `configs/prior_small.yaml`. Trained the default prior on CPU: 5120 images from 640 heads (189 s), 3478 steps in 15 minutes on 2 threads. The dataset and checkpoint live in the git-ignored `outputs/prior/`.
- **Why:** The prior on brain signals needed by diffusion posterior sampling (README stage 3, D-009).
- **Limits:** The prior is weak on fine structure: samples have the right brain boundary, intensity distribution and power spectrum, but vessels appear as blobs and short segments, not long continuous ones. It is trained only on this simulator's procedural CBV maps. The saved prior was stopped by the wall-time limit, so its step count (3478) is not reproducible from the config alone. On a shared machine 2-thread training needs `OMP_WAIT_POLICY=passive`.
- **Files:** `src/neurosim/recon/{seeding,cbv_images,transform,unet,diffusion,train,checkpoint}.py`, `scripts/{make_prior_dataset,train_prior}.py`, `configs/prior_{default,small}.yaml`, `tests/unit/recon/`, `evals/recon/`.
- **Evals added:** E-RECON-001 denoiser against the optimal linear (Wiener) denoiser: **failing and left failing**. The network beats the Wiener filter at every noise level, by 23 % at alpha_bar 0.9 but only 11 %, 6 % and 2 % at 0.7, 0.5 and 0.3, against a required 10 % at every level. E-RECON-002 forward process matches the schedule (passing). E-RECON-003 samplers reproduce a Gaussian with its exact denoiser (passing). E-RECON-004 sample statistics match held-out images (passing). Unit tests: 71 passing.

### 2026-11-17 — Record design decisions D-006 to D-016
- **What:** Added design decisions D-006 to D-016 covering the Green's-bank forward model, the Born approximation and the two data fidelities, the k-Wave solver settings, PyTorch, the paired clean run, model-bank beamforming, the absorption exponent, the blood scatterer model, material constants that need confirmation, the plane-aligned CT slab, and development scale. Added the `Scene` / `TrialSet` contract types in `src/neurosim/data/types.py`.
- **Why:** These choices were made while building phases 1 to 3 and change results; CLAUDE.md section 3 requires them to be recorded rather than left as silent defaults. D-011 and D-014 in particular need the team's confirmation.
- **Files:** `ROADMAP.md`, `src/neurosim/data/types.py`.

### 2026-11-17 — fUS imaging chain: synthesis, beamforming, Doppler, operators (Phase 2)
- **What:** Added the imaging chain on top of `GreensBank`: typed `ImagingConfig` with range-aliasing validation (`fus/config.py`, `fus/window.py`); Gaussian two-way pulse and frequency grid (`fus/pulse.py`); medium Green's function G = B * G_ref (`fus/greens.py`); Born channel synthesis and static skull clutter (`fus/synthesis.py`); delay-and-sum as phase conjugation against a model bank, with f-number and Hann options and an analytic noise gain (`fus/beamform.py`); SVD clutter filter, cutoff rules and power Doppler (`fus/doppler.py`); `psf_operator` and `pd_operator` built from the same factors as synthesis and DAS (`fus/operators.py`); blood scatterers (density proportional to CBV) and tissue scatterers (`fus/scatterers.py`); electronic noise and rigid tissue micro-motion on sub-indexed streams (`fus/noise.py`); phase-screen banks (`fus/screen.py`); `acquire_frames`, `acquire_power_doppler`, `statistical_power_doppler`, `estimate_cost` (`fus/acquire.py`); `scripts/run_fus.py`; `configs/fus_default.yaml` (128 elements, 2 MHz, 9 angles over ±10°) and `configs/fus_small.yaml`. `fus/reference.py` now uses the large-argument Hankel expansion where k r >= 20 (equal to `hankel1` to 1e-11, about 20 times faster).
- **Why:** Phase 2 (transmit sequence, scatterers, electronic noise, processing chain, fast path) and both data fidelities of D-007.
- **Design notes (see D-011, D-013):** `das` and `psf_operator` take a model bank instead of a delay table. The beamformer is normalised to unit scatterer gain under its model, so a corrected beamformer restores the peak by construction and pays for it in noise gain where the model field is weak. Blood scatterers carry random signs so the mean density does not reflect coherently, and move on re-entrant paths so density stays proportional to CBV. Static skull clutter is folded into the ROI time window, not time-gated (an upper bound on what a gated scanner sees).
- **Limits:** Channel data exist only as spectra; there is no time-domain RF output. The default config costs roughly 20 s per frame with 12 000 scatterers, about an hour per 200-frame power Doppler image, so sweeps must use the statistical fidelity. The statistical tier draws pixels independently (no spatial speckle correlation) and does not model SVD loss. No eval yet checks `static_fmc` clutter or tissue micro-motion against an independent reference.
- **Files:** `src/neurosim/fus/{config,pulse,window,greens,synthesis,beamform,doppler,operators,scatterers,noise,screen,acquire,reference}.py`, `scripts/run_fus.py`, `configs/fus_default.yaml`, `configs/fus_small.yaml`, `tests/unit/fus/*`, `evals/fus/test_e_fus_010..018_*.py`, `docs/ARCHITECTURE.md`.
- **Evals added (all passing):** E-FUS-010 PSF widths against diffraction theory (within 3 %); E-FUS-011 localisation (0.19 pixel); E-FUS-012 SVD clutter filter (61 dB gain, 97 % of blood kept); E-FUS-013 operator against the explicit path (3e-7); E-FUS-014 statistical against scatterer tier (mean +0.3 %); E-FUS-015 activation recovery in water (+40.6 % for +40 % CBV); E-FUS-016 aberration correction with the true bank (0.1 dB from water; conventional DAS loses at least 5.7 dB); E-FUS-017 determinism and noise-stream isolation; E-FUS-018 noise-floor formula. Two evals failed on their first run and passed with unchanged thresholds after fixes: E-FUS-014 (all-positive blood amplitudes made the mean density a coherent reflector; fixed in the simulator) and E-FUS-015 (the eval's uniform flow field gave only 2–3 independent speckle realisations; fixed in the eval set-up). Unit tests: 98 passing.

### 2026-11-17 — Green's-bank backends (Phase 2, acoustic solver)
- **What:** Added `fus/backends` with `compute_bank` and `estimate_cost` behind one interface and three backends. `analytic`: the reference medium, B = 1. `ray`: straight rays with travel time, power-law absorption, flux-normalised interface transmission and a paraxial spreading factor; exposes `ray_travel_times`. `kwave`: k-wave-python 0.6.2 pure-Python solver, one simulation per element, referenced to the same solver in the homogeneous reference medium (shifted and mirrored across elements), direct DFT at the requested frequencies, and `static_fmc` from medium-minus-reference recordings at the array. Typed `BackendConfig`, layered test phantoms, and `scripts/compute_bank.py`.
- **Why:** The bank B = G_medium / G_ref is the only interface between the skull acoustics and the imaging chain (D-006, D-007).
- **Decisions (see D-008, D-012):** k-Wave's dispersion term is off by default. With it on, bone-like absorption at y = 1.1 raises the simulated phase speed about 21 % above the sound-speed map and the loss falls below the power law, so the reference tier would not simulate the medium that `PlaneMedium` describes. Default CFL is 0.1 for the reference tier because of the k-space phase error next to bone.
- **Limits:** Full-resolution full-wave is far beyond a laptop: about 10^6 grid points and 23 000 steps is an extrapolated 2 to 2.5 hours per element on one core, roughly 300 core-hours for 128 elements. The `ray` backend has no refraction and no reverberation. The ratio G_medium / G_ref is ill-conditioned in the directivity nulls of elements wider than a wavelength (the k-Wave backend raises there).
- **Files:** `src/neurosim/fus/backends/*`, `scripts/compute_bank.py`, `tests/unit/fus/backends/*`, `evals/fus/test_e_fus_001..008_*.py`.
- **Evals added (all passing):** E-FUS-001 k-Wave against the analytic Green's ratio (1.1e-4); E-FUS-002 slab delay (ray 0.40 %, k-Wave 0.21 %); E-FUS-003 slab attenuation (ray 0.08 %, k-Wave 1.0 %); E-FUS-004 interface transmission loss; E-FUS-005 ray against k-Wave phase (0.107 rad rms); E-FUS-006 reverberation switch (−21.4 dB against −20 dB, a thin margin); E-FUS-007 reciprocity; E-FUS-008 absorption keeps the sound speed. **E-FUS-003 first failed** at 5.65 % against 5 % with the dispersion term on; the threshold was kept and the backend default changed as described above. Unit tests: 79 passing.

### 2026-11-17 — CT-derived skull in the imaging plane; shared constants
- **What:** Added `neurosim.data.ct_prior`. The head's basis-material fractions are resampled onto a thin slab aligned with the imaging plane (a tilted-gantry acquisition; voxels outside the head volume are air) and scanned with `ct.simulate_ct_fractions`, so the central CT slice is the imaging plane. `ct_plane_hu` interpolates the slab onto the fine acoustic grid and `ct_plane_medium` applies `ct.acoustics.hu_to_acoustic` to give a `PlaneMedium` (bone label where HU >= 300, CT-estimated porosity, no hidden sound speed, no CBV). Nominal or sampled HU mapping; cost estimate; `configs/ct_prior_default.yaml`. Removed duplication: constants typed in both `head` and `ct` moved to `common/constants.py` (NIST ICRU-44 densities 1060 and 1920 kg/m^3, the Aubry 2003 sound-speed end points and absorption exponent, the default absorption power-law exponent 1.1).
- **Why:** Phase 3 "HU -> acoustics" and the CT-derived skull prior of the reconstruction (D-002); scanning every axial slice an oblique plane crosses would take tens of minutes. One source of truth for constants (CLAUDE.md section 2).
- **Limits:** The slab is scanned as an isolated block about 6 cm across, so photon noise is about 4 HU and beam hardening is weaker than in a head scan; the CT noise switch therefore barely affects this prior. The returned `CtVolume` is in the slab frame (stored in `meta["slab_frame"]`). CT-derived skull speed is 68–88 m/s low on average.
- **Files:** `src/neurosim/data/ct_prior.py`, `configs/ct_prior_default.yaml`, `tests/unit/data/test_ct_prior.py`, `evals/data/`, `src/neurosim/common/constants.py`, `src/neurosim/head/materials.py`, `src/neurosim/ct/attenuation.py`, `src/neurosim/ct/config.py`, `docs/ARCHITECTURE.md`.
- **Evals:** E-DATA-001 **passing**, at the low end of the band: R^2 of CT-derived against true skull sound speed is 0.29, 0.25 and 0.26 for seeds 0–2 (band 0.23–0.53). The loss from the latent 0.5 is mostly spatial resolution (0.5 mm voxels and CT blur against 1–1.5 mm tables), not noise, kVp or mapping constants. E-DATA-002 **failing and left failing**: the largest skull-interface error along the central line is 0.54 mm against the 0.5 mm threshold. It is not a registration error (the skull centre agrees within 0.07 mm): thresholding blurred CT at 300 HU makes the bone label about 0.9 mm too thick. Head and CT evals re-run after the constant move, values identical. Unit tests: 34 new, all passing.

### 2026-11-17 — CT scanner model (Phase 3)
- **What:** Added `neurosim.ct`: SpekPy tungsten spectrum (kVp, Al filtration, mAs to photons per detector element per view); basis-material attenuation from xraydb with NIST compositions (air, water, ICRU-44 soft tissue and cortical bone); a vectorised ray-driven fan-beam projector (equiangular detector, chunked over views); polyenergetic Beer–Lambert on the sinogram with an energy-integrating detector, so beam hardening appears by itself; Poisson photon noise per slice from `("ct_photon_noise", iz)`; a water beam-hardening correction; fan-beam filtered back-projection (Kak & Slaney ch. 3) with ramp, Shepp–Logan and Hann kernels; HU calibration from a water and air scan at the same settings; the Aubry 2003 HU to (sound speed, density, absorption) map with nominal and randomised constants (`ct_hu_mapping` stream); a cost estimate; HDF5 I/O with provenance; `scripts/run_ct.py`; `configs/ct_default.yaml` (clinical geometry, 8 mm slab) and `configs/ct_small.yaml`.
- **Why:** Phase 3. The CT-derived skull is the deliberately imperfect prior for reconstruction (D-002); kVp and kernel are adjustable because both shift the HU-to-sound-speed relation (Webb 2018).
- **Limits:** No bow-tie filter, heel effect, scatter, electronic noise or detector blur; slices are infinitely thin. The isocentre is fixed at head-frame x = y = 0 and a box-region head is scanned as an isolated block. The nominal Aubry 2003 absorption gives a CT-derived skull absorption about twice the head's ground truth (configurable; see D-014). The Marquet 2009 constants could not be checked against the paper.
- **Files:** `src/neurosim/ct/{config,spectrum,attenuation,projector,recon,detector,calibration,simulate,acoustics,io,phantoms}.py`, `scripts/run_ct.py`, `configs/ct_default.yaml`, `configs/ct_small.yaml`, `tests/unit/ct/`, `evals/ct/`.
- **Evals added (all passing):** E-CT-001 HU calibration (water +0.2 HU, air −998 HU); E-CT-002 attenuation against NIST; E-CT-003 projector chords; E-CT-004 monoenergetic FBP; E-CT-005 cortical-bone HU (1624 HU at 120 kVp); E-CT-006 kVp dependence (80:140 kVp ratio 1.44, against 1.42–1.53 in Webb 2018); E-CT-007 noise scaling; E-CT-008 kernel effect; E-CT-009 determinism and slice-noise isolation; E-CT-010 beam hardening and its correction; E-CT-011 porosity recovery. **E-CT-003 was redesigned after failing:** on a 2 mm grid it gave 1.85 % against the 1 % threshold, from the pixel representation of a sharp edge for grazing rays, not from the projector. The threshold was kept and the eval moved to the 0.5 mm production pixel size (0.39 %). Unit tests: 83 passing.

### 2026-11-17 — Ground-truth head package (Phase 1)
- **What:** Added `neurosim.head`: a procedural, seeded 3D head. Anatomy is a deformed-ellipsoid scalp with six strictly positive smooth thickness maps (radial signed-distance fields of the seven surfaces; skull about 6.5 mm at the vault and about 3.5 mm at the temporal windows; outer table, diploë, inner table). Skull porosity is a three-layer profile times a correlated texture. `hidden_c` is a bounded correlated field whose amplitude is solved per volume so that porosity explains `porosity_r2` (default 0.5) of skull sound-speed variance. `materials.py` derives sound speed, density, absorption (Aubry 2003 mixing law; soft tissue from the Aubry 2022 benchmark table) and CT basis-material fractions from `(labels, porosity, hidden_c)` only. CBV ground truth: grey/white baseline with a procedural vessel texture, a cortical activation patch, a blood velocity field, and a block design convolved with a double-gamma HRF. Plane sampling interpolates the latent fields and re-derives the acoustics. Four skull-effect ablations. HDF5 save/load with provenance, `scripts/generate_head.py`, `scripts/plot_head.py`, and default (80 mm box at 0.5 mm) and small (64 mm box at 2 mm) configs.
- **Why:** Phase 1; single source of truth for the ultrasound medium and the CT (D-002), with switchable skull effects (D-005).
- **Choices to confirm (see D-014):** bone and pore densities follow NIST ICRU-44 (1920 and 1060 kg/m^3, as the CT uses) instead of Aubry 2003 (2100 and 1000), so the acoustic density equals the mass the CT sees; absorption end points (1.4 and 11.2 dB/cm at 0.5 MHz) are fitted to the Aubry 2022 benchmark values, not Aubry 2003's 0.2 and 8 dB/mm; the hidden sound-speed component needed for `porosity_r2 = 0.5` has a standard deviation of about 220–250 m/s.
- **Limits:** `generate_head` returns `GeneratedHead` (a `HeadVolume` plus its material parameters). `sample_plane` rejects planes that leave the head volume; the default box holds a plane about 50 mm wide by 55 mm deep. The cortex is a smooth 2.5 mm shell without gyri, so the activation in a plane is a thin arc. Porosity, `hidden_c` and CBV textures are tied to the voxel grid (anatomy is not). The optional MUG500+, CQ500 and SkullGAN skull paths are not built.
- **Files:** `src/neurosim/head/{config,materials,fields,anatomy,microstructure,vasculature,cbv,generate,plane,ablations,io}.py`, `configs/head_default.yaml`, `configs/head_small.yaml`, `scripts/generate_head.py`, `scripts/plot_head.py`, `tests/unit/head/`, `evals/head/`.
- **Evals added (all passing):** E-HEAD-001 skull thickness and layer proportions; E-HEAD-002 property ranges; E-HEAD-003 porosity R^2; E-HEAD-004 plane resolution independence; E-HEAD-005 determinism and cbv-stream isolation; E-HEAD-006 ablation signatures; E-HEAD-007 X-ray/acoustic mass consistency; E-HEAD-008 grey/white CBV fractions; E-HEAD-009 task response against numerical convolution. E-HEAD-002 failed on its first run (skull sound speed 1499.9999 m/s from float32 rounding); fixed in code, threshold unchanged. Unit tests: 85 passing.

### 2026-11-17 — Phase 0: shared core, packaging and eval harness
- **What:** Added `docs/ARCHITECTURE.md` (module boundaries and data contracts) and the contract type files `src/neurosim/{head,fus,ct}/types.py` and `src/neurosim/fus/reference.py`. Added `pyproject.toml` (setuptools, src layout, dependencies pinned with `==`, extras `recon` and `dev`), `.gitignore`, the `neurosim` package skeleton and `neurosim.common`: `seeding` (`SeedTree`: named, order-independent streams on `SeedSequence` spawn keys, with child subtrees), `units`, `constants`, `config` (strict frozen-dataclass loading, canonical YAML, config hash), `grid` (`Grid3D`, `Grid2D`, `PlaneSpec`, volume and plane sampling), `io` (byte-deterministic HDF5 bundles with provenance) and `evalkit` (`@eval_case`, `report`). `scripts/build_registry.py` generates `evals/REGISTRY.md` from the eval decorators and the latest results, so the registry is never typed by hand.
- **Why:** One source of truth for randomness, units, constants, grids, config validation and output format before the head, fUS and CT packages are built on top (D-004; CLAUDE.md sections 1 and 2).
- **Notes:** Built with Python 3.11 through `uv`; the package supports Python 3.10 and later. Water and air constants use a 20 °C reference state; `C_WATER` and `RHO_WATER` are marked "assumed, to verify" (see open items). Seed sub-indices are limited to below 2^32.
- **Files:** `docs/ARCHITECTURE.md`, `pyproject.toml`, `.gitignore`, `src/neurosim/**/__init__.py`, `src/neurosim/common/*`, `src/neurosim/{head,fus,ct}/types.py`, `src/neurosim/fus/reference.py`, `scripts/{run_evals,build_registry}.py`, `evals/common/*`, `evals/REGISTRY.md`, `tests/unit/common/*`, `tests/unit/scripts/*`.
- **Evals added:** E-COMMON-001 (bundle writes are byte-identical across processes; passing), E-COMMON-002 (a seed stream depends only on root seed, name and sub-index; passing). Unit tests: 100 passing.

### 2026-11-16 — Add CLAUDE.md
- **What:** Added `CLAUDE.md` with working rules for the repo: distinct physics evals with a registry (`evals/REGISTRY.md`, one claim per eval, thresholds fixed in advance), separate from unit tests; clean, non-duplicated code (single source of truth for constants, units, grids and randomness); grounding every number in a source; and logging every change here.
- **Why:** To keep the simulator trustworthy and the code base clean as it grows.
- **Files:** `CLAUDE.md`, `ROADMAP.md`

### 2026-11-16 — Add README and ROADMAP
- **What:** Added `README.md`, a project overview drawn from the full 3-page proposal (motivation, the three skull effects, the method, the three stages, the planned layout and key references). Added `ROADMAP.md` with phases 0–5, design decisions D-001 to D-005 and this change log.
- **Why:** To set the plan for the Wednesday goal (head, fUS sensor and CT scanner simulation) and to keep a structured record of every later change.
- **Note:** The proposal attributes the "23–53% of sound-speed variability" figure to Drainville et al. (2023). That figure comes from Webb et al. (2018); Drainville et al. cite a figure of about 50%. The README cites Webb et al.
- **Files:** `README.md`, `ROADMAP.md`

### 2026-11-16 — Add project proposal
- **What:** Added page 1 of the COS 597Y project proposal.
- **Files:** `project-proposal.pdf` (commit `eb474b3`)

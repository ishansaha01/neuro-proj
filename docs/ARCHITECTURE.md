# Architecture and interface contracts

This file fixes the module boundaries and the data contracts between them. Code in
`src/neurosim/` must match it. Change a contract here first (and log it in
`ROADMAP.md`), then change the code.

Read `README.md`, `ROADMAP.md` and `CLAUDE.md` first. The rules in `CLAUDE.md`
(evals separate from unit tests, one source of truth, seeded randomness, every
number sourced) apply to everything below.

## 1. Conventions

- **Units:** SI inside the code (m, s, Hz, kg/m^3, m/s, Pa). The one exception is
  acoustic attenuation, stored as the power-law prefactor `alpha0` in
  dB/(cm·MHz^y) with one global exponent `y` (k-Wave's convention). All
  conversions live in `common/units.py`.
- **Head frame (3D):** right-handed, origin at the head centre, metres.
  `x` = left to right, `y` = posterior to anterior, `z` = inferior to superior.
  Volumes are C-ordered arrays indexed `[ix, iy, iz]`.
- **Imaging-plane frame (2D):** `x` = lateral along the array (0 at the array
  centre), `z` = depth (0 at the array face, positive into the head), metres.
  Plane maps are indexed `[iz, ix]` (rows are depth).
- **Probe frame (3D, D-024):** `x` = lateral (the 2D plane's `x`), `y` = elevation
  (`u_depth x u_lateral`), `z` = depth, origin at the array centre, metres. Volume
  maps in the probe frame are `Grid3D` arrays indexed `[ix, iy, iz]`, like head
  volumes; points are `(x, y, z)`. The probe frame's `y = 0` plane is exactly the
  2D imaging plane of the same probe pose, so 2D and 3D runs of one pose can be
  compared.
- **dtype:** float32 for stored fields, complex64 for stored spectra, float64
  inside solvers where accuracy needs it.
- **Time convention for spectra:** `exp(-i ω t)`; a delay `τ` multiplies a
  spectrum by `exp(+i ω τ)`.
- **Randomness:** only through `common.seeding.SeedTree`. No global `np.random`
  calls, no unseeded generators, no `torch.manual_seed` outside `recon/`'s single
  seeding helper (which derives its seed from the tree).
- **Purity:** physics functions take arrays and parameters and return arrays.
  File I/O stays in `scripts/`, `common/io.py` and each package's own `io.py`
  (plus `data/sweep.py`, which writes datasets); plotting and config loading stay
  in `scripts/`.

## 2. Package layout and ownership

```
src/neurosim/
  common/    seeding, units, constants, config machinery, grids, I/O, eval harness
  head/      3D anatomy, skull microstructure, material maps, CBV signal
  fus/       transducer, Green's-function backends, synthesis, beamforming, Doppler
  ct/        X-ray spectrum, attenuation, projector, reconstruction, HU -> acoustics
  data/      pipeline (one config + one seed -> one run), sweep driver, dataset format
  recon/     baselines, diffusion prior, DPS / BlindDPS, metrics
configs/     YAML, one file = one reproducible run
scripts/     thin command-line entry points
tests/unit/  fast code checks, mirrors the package layout
evals/       physics checks, one claim each, registered through the eval harness
```

Dependency direction (no cycles): `common` <- `head` <- {`fus`, `ct`} <- `data`
<- `recon`. `fus` and `ct` may import `head.types` and `head.materials` only.

## 3. `common`

| Module | Contract |
|---|---|
| `seeding.py` | `STREAMS`: an append-only tuple of stream names. `SeedTree(root_seed)`; `tree.rng(name, *sub) -> np.random.Generator`; `tree.seed_int(name, *sub) -> int`. A stream depends only on `(root_seed, name, sub)`, never on call order. |
| `units.py` | Named conversion functions only, e.g. `db_cm_mhz_to_np_m(alpha0, f_hz, y)`, `np_to_db`, `hu_from_mu(mu, mu_water, mu_air)`. |
| `constants.py` | Universal constants (water, air, reference sound speed `C_REF`) each with a source comment. Names of CT basis materials `BASIS_MATERIALS`. |
| `config.py` | `load_yaml(path)`, `from_dict(cls, d)` (strict: unknown key, wrong type or out-of-range value raises `ConfigError`), `to_dict(obj)`, `config_hash(obj)`. Config classes are frozen dataclasses; ranges come from field metadata. |
| `grid.py` | `Grid3D(shape, spacing, origin)`, `Grid2D(shape, spacing, origin)`, `PlaneSpec(origin, u_lateral, u_depth)` (plane embedded in the head frame), `plane_points(plane, grid2d) -> (nz, nx, 3)`, `ProbeFrame(origin, u_lateral, u_elevation, u_depth)` with `frame.plane() -> PlaneSpec` (its `y = 0` plane) and `frame_points(frame, grid3d) -> (nx, ny, nz, 3)`, `sample_volume(volume, grid3d, points, order)` (trilinear or nearest; used by head, fus and ct). |
| `io.py` | `save_bundle(path, arrays, attrs)` / `load_bundle(path)` on HDF5, byte-deterministic (no timestamps, fixed chunking). `provenance(config, seed)` returns config YAML, config hash, root seed, git commit, package version; every output stores it. |
| `evalkit.py` | `@eval_case(id, claim, reference, metric, threshold, seeds)` decorator and `report(eval_id, value, passed, note)`; results go to `evals/results/<id>.json`. `scripts/build_registry.py` regenerates `evals/REGISTRY.md` from the decorators and the latest results, so the registry is never typed by hand. |

Streams (append only): `anatomy`, `skull_microstructure`, `hidden_soundspeed`,
`cbv`, `tissue_scatterers`, `blood_scatterers`, `us_electronic_noise`,
`ct_photon_noise`, `tissue_motion`, `ct_hu_mapping`, `dataset_sweep`,
`speckle_statistical`, `diffusion_training`, `recon_sampling`.

## 4. `head`

`head/types.py` holds the contract types (see the file). In short:

- `HeadVolume`: `grid`, tissue `labels`, signed-distance fields of every tissue
  surface (`sdf`), `porosity`, `hidden_c` (the part of sound speed X-rays cannot
  see), acoustic maps (`sound_speed`, `density`, `attenuation`), CT basis-material
  volume fractions (`material_fractions`), and the CBV model (`cbv_baseline`,
  `activation`, `blood_velocity`). `generate_head` returns `GeneratedHead`, a
  `HeadVolume` that also carries the `MaterialParams` it was built with, so
  `sample_plane` can apply the same mapping.
- `PlaneMedium`: the same quantities sampled on a fine `Grid2D` in one imaging
  plane. `VolumeMedium` (D-024): the same quantities on a `Grid3D` in the probe
  frame, with the full 3-component blood velocity. Both share their maps through
  one base type, so `head/ablations.py` and `remove_skull` serve both.

Rules:

1. **One latent microstructure (D-002).** Acoustic and X-ray properties are both
   pure functions of `(labels, porosity, hidden_c)` in `head/materials.py`.
   `hidden_c` enters the acoustic map only.
2. **Resolution independence.** `sample_plane(head, plane, grid2d)` and
   `sample_frame(head, frame, grid3d)` (one implementation; the plane call is a
   wrapper) interpolate
   the *latent* fields (`sdf`, `porosity`, `hidden_c`) to the fine grid, thresholds
   the SDFs into labels, then applies the same material mapping. It never
   interpolates sound speed directly.
3. **CBV signal.** `cbv(x, t) = cbv_baseline(x) * (1 + a(t) * activation(x))`,
   with `a(t)` = task design convolved with a hemodynamic response function.
4. **Skull-effect switches (D-005)** are pure transforms of a `PlaneMedium` or `VolumeMedium` in
   `head/ablations.py`: homogeneous skull (no aberration from heterogeneity),
   zero bone absorption, matched impedance (no reverberation), and `remove_skull`
   (the paired clean run, D-010).

## 5. `fus`: three-tier forward model (D-006, D-007)

Blood and brain-tissue scatterers are weak, so the received signal is linear in
them (Born approximation) while the skull is treated exactly. Everything the
skull does is captured once per skull in a **Green's bank**:

```
B[f, e, r] = G_medium(r, e, f) / G_ref(r, e, f)
```

the ratio of the one-way transfer function from array element `e` to ROI point
`r` in the real medium to that in a homogeneous reference (`C_REF`, no
absorption). `B` varies slowly in `r`, so it is stored on a coarse ROI grid and
interpolated; `G_ref` is analytic (2D: Hankel function `(i/4) H0(kr)`; 3D:
`exp(ikr)/(4 pi r)`, D-024) and evaluated exactly at any point. By reciprocity the same `B` serves transmit and receive, up to the
constant density ratio between the array face and the scatterer (E-FUS-020),
which the synthesis folds into the scatterer amplitude.

Backends behind one interface `compute_bank(medium, transducer, roi, freqs, cfg) -> GreensBank`:

| Backend | Physics | Cost | Use |
|---|---|---|---|
| `analytic` | Homogeneous medium, `B = 1` | none | water evals, upper bound |
| `ray` | Straight rays through the medium: travel-time and absorption integrals, interface transmission loss. No refraction, no reverberation. Outside its validity beyond about 9 mm off axis at 2 MHz (E-FUS-021) | seconds | tests and small evals |
| `bent_ray` | Refracted first-arrival rays: eikonal travel times, absorption along the bent path, angle-dependent interface transmission, no energy beyond grazing. No reverberation, no later arrivals | tens of seconds | **production data and correction models** (D-021) |
| `kwave` | Full wave (k-wave-python, pure-Python k-space backend): aberration, absorption, refraction, reverberation | one simulation per element | reference tier |

Nothing outside `fus/backends/` imports a solver.

On top of a bank (`fus/types.py` has the types):

1. **Channel synthesis.** `channel_spectra(bank, scatterers, sequence)` returns
   frequency-domain channel data `[f, angle, element]` for a set of point
   scatterers (position, complex amplitude). A plane-wave transmit is a delayed
   sum of element transmits.
2. **Beamforming.** `das(spectra, pixel_grid, model_bank, sequence)` is
   delay-and-sum with coherent compounding, written as phase conjugation against
   a *model* bank and normalised to unit scatterer gain under that model. With
   the homogeneous bank it is conventional DAS at `C_REF` (as a real scanner
   does); with a `ray` bank through a given sound-speed map (true skull or
   CT-derived skull) it is aberration-corrected beamforming (D-011).
3. **Doppler.** Frames -> SVD clutter filter (Demené 2015) -> power Doppler.
4. **Operators.** `psf_operator(bank, pixel_grid, source_grid, model_bank, sequence) -> A`
   (complex, `[n_pix, n_src]`) is built from 1 and 2 applied to unit scatterers, so
   there is no second implementation. For blood with random phases the expected
   power Doppler image is linear in CBV: `E[PD] = H @ cbv`, `H = |A|^2`
   (`pd_operator`). `H` is the image-domain forward model used by `recon`.

Two fidelities produce data, chosen in the config:

- `scatterer`: explicit moving blood scatterers and tissue scatterers, frame by
  frame, plus static skull clutter and electronic noise. Physically explicit; slow.
- `statistical`: `PD = H @ cbv` plus a noise floor, with speckle whose variance
  follows from blood motion: `fus.speckle` gives each pixel a number of
  independent blood frames from the local velocity, the resolution cell and the
  ensemble duration (D-022). Fast. Its mean is validated against `scatterer` by
  E-FUS-014 and E-DATA-009, its variance by E-FUS-022.

### 5.1 Three-dimensional ultrasound (D-024)

The same three tiers in the probe frame, with these contract changes:

- **Transducer.** `MatrixTransducer` (`n_x x n_y` elements, pitches, element size);
  every transducer exposes `element_positions() -> (n_el, 3)` (z = 0).
- **Transmits.** A plane-wave transmit is a pair of tilts `(ax, ay)`; its direction
  is `(sin ax, sin ay, sqrt(1 - sin^2 ax - sin^2 ay))` and element `e` fires at
  `(x_e sin ax + y_e sin ay) / C_REF`. With `ay = 0` this is the 2D sequence.
- **Ray-parameter bank.** The 3D `bent_ray` backend returns a `RayBank`, not a
  per-frequency `GreensBank`: per element and ROI node it stores the travel-time
  residual `tau - L / C_REF`, the frequency-independent amplitude `W S T` and the
  absorption integral `integral alpha0 ds`, float32, on a `Grid3D` ROI
  (`fus/backends/bent_ray3d.py`). `bank.spectra(freqs, elements)` rebuilds
  `B = W S T exp(-A(f)) exp(i w (tau - L / C_REF))` exactly, for a chunk of elements
  (E-FUS-029 in homogeneous media). `RayBank.homogeneous` is the `analytic` backend:
  zero residual, unit amplitude and no absorption. Interpolation to arbitrary points is
  trilinear (8 corners); it is added with the imaging chain (Phase 6 step 5).
- **Spreading.** In 3D the ray amplitude is that of a point source in locally
  plane-parallel layers (D-026): `S^2 = rho_r c_r c_e L^2 / (rho_e K M)`, with
  `K = cos(theta_e) cos(theta_r) integral c ds / cos^2(theta)` (the in-plane factor of
  2D) and `M = integral c ds` (the out-of-plane factor), accumulated along the traced
  ray; exactly 1 in a homogeneous medium (E-FUS-029), and checked against layered ray
  theory through a flat slab (E-FUS-030).
- **Eikonal.** `fus/backends/eikonal3d.py`, the factored first-order sweeping
  solver of `eikonal.py` on a `Grid3D`.
- **Operators.** `A` and `H = |A|^2` are sparse: an entry `(pixel, source)` exists
  only inside a support box around the pixel (`OperatorSupport`), chosen so the
  dropped energy stays below 1 % (E-FUS-034). Beamformer weights are built per
  frequency chunk and never stored whole. `E[PD] = H @ (cbv * cell_volume)`.
- **Speckle.** `fus.speckle` uses the 3-component blood velocity and a 3D
  resolution cell (lateral, elevation, axial correlation lengths).
- **Full wave.** 3D k-Wave appears only in evals, on small low-frequency cases.

## 6. `ct`

`simulate_ct(head, cfg, tree) -> CtVolume` (HU on a `Grid3D`, for a slab of
slices around the imaging plane, a thick slab around a 3D probe volume, or the
whole head):

polyenergetic spectrum (SpekPy) -> per-voxel `μ(E)` from `material_fractions`
and elemental mass-attenuation data (xraydb, cross-checked against NIST XCOM
values) -> fan-beam ray-driven projection of each basis material (line integrals
are energy-independent, so each material is projected once) -> polyenergetic
Beer–Lambert on the sinogram -> Poisson noise -> filtered back-projection with a
choice of kernel -> HU calibration with water and air.

`hu_to_acoustic(hu, mapping, bone_threshold_hu) -> (sound_speed, density,
attenuation)` is the clinical linear map (Aubry 2003, Marquet 2009); the bone
threshold is a config value (`HuMappingConfig.bone_threshold_hu`). `sample_hu_mapping(tree, cfg, *sub)`
draws its constants within the bounds in `cfg.hu_mapping` (Webb 2018). This CT-derived
skull is the prior used by `recon`.

## 7. `data` and `recon`

- `data.pipeline.run(cfg, root_seed) -> (Scene, TrialSet)`: head -> plane ->
  banks (skull and no-skull) -> CT -> CT-derived skull -> operators -> trials.
  One config, one seed, one bundle on disk (`data.io.save_run`). `Scene` and
  `TrialSet` (`data/types.py`) are the contract `recon` consumes; a `Scene`
  carries, per beamformer, the operator, the noise floor and the per-pixel
  independent-frame counts (`effective_frames`, `noise_frames`).
- `data.volume_scene.build_volume_scene(cfg, tree)` is the 3D counterpart of
  `build_scene` (D-024): head -> probe frame -> `VolumeMedium` (true, effects,
  skull removed, CT-derived) -> `RayBank`s -> sparse operators -> trials. Trial
  arrays are shaped `(n_images, *pixel_shape)` in both cases.
- `data.sweep`: grids or random sweeps over skull seed, frequency, probe pose,
  target region and noise switches; writes the paired dataset.
- `recon`: baselines (uncorrected DAS, CT-corrected DAS, true-skull DAS, no
  skull), a small diffusion prior on clean CBV images (PyTorch, D-009), DPS with
  known `H`, BlindDPS with skull parameters (per-element delay and amplitude)
  initialised from the CT, and the metrics in the README.

## 8. Scale

Development and tests run on 2 cores and 7 GB. 3D runs (D-024) are sized for an
Apple M5 Pro with 15 cores and 24 GB; their cost constants are measured there. Unit tests for one package finish
in under a minute; one eval finishes in a few minutes at most. Every simulation
entry point estimates grid size, memory and run time before it starts and prints
the estimate (`CLAUDE.md` section 3). Full-resolution runs are launched by the user.

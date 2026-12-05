# handoff/

Scratch material from the working session of 4 Dec 2026. Start with `../HANDOFF.md`.

Nothing here is package code: it is not imported by `neurosim`, not covered by the unit tests
and not held to the rules of `CLAUDE.md`. It is kept so that every exploration quoted in the
ROADMAP change log of 4 Dec can be re-run. Delete the folder before merging if `main` should
stay clean; the ROADMAP entries then need a line saying where the scripts went.

Every script takes the repository path as its first argument and imports the eval files or
package modules of that checkout, so it follows later changes to them. Run with the project
environment active (`pip install -e ".[recon,dev]"`).

| Folder | What | ROADMAP entry (4 Dec) |
|---|---|---|
| `explorations/calibration/` | `coherence_013.py`, `coherence_013_exact.py`, `normalised_013.py`: E-RECON-013's scenes under brightness and coherence criteria, with fixed-path and exact weights. `calibrate_014.py`: E-RECON-014 with the criterion swapped. `identifiability_014.py`: parts of the skull family held fixed, starts at the truth, error gauges. The `.json` and `.txt` files are the outputs quoted. Each run takes under about 3 minutes on 2 cores. | "a coherence criterion does not make E-RECON-013 or E-RECON-014 pass"; "the true skull is not a maximum of the focus criterion" |
| `explorations/decoder/` | `lag_decoders.py`: decoders over the last 5 images, on reduced 3D runs. Usage: `python lag_decoders.py <repo> out.json <run3d.h5> ...`. | "A filtered decoder beside the averaged one" |
| `explorations/frequency_2d/` | Three run configs (2 MHz; 1 MHz at the same aperture; 1 MHz with 12 dB less signal-to-noise), `score.py` and `ct_delays.py`, and their outputs for seeds 0 to 2. Make a run with `python scripts/run_pipeline.py --config <yaml> --seed <s> --out <name>_seed<s>.h5` (2 to 4 min each), then `python score.py out.json <runs...>`. | "1 MHz against 2 MHz on three 2D demo scenes" |
| `explorations/reduced_runs/` | Configs of the toy 3D subjects used as plumbing checks (a coarse head, a 7 x 7 x 7 voxel cube): `python scripts/run_sim3d.py --config <yaml> --seed 0 --out <dir>/seed0 --workers 2`, about 5 to 10 min on 2 cores. Their numbers are not results. | the three code entries of 4 Dec |

"""Full-wave (k-Wave) Green's functions of a 3D subject's true head, from every element to
every voxel (D-038, docs/PLAN-skull-speed.md experiment 16).

Usage, one step per call (the element runs are independent, for an array of GPU jobs):
``python scripts/fullwave_greens3d.py plan --config configs/sim3d_demo.yaml --seed 0
--out-dir outputs/fullwave/seed0``, then ``reference``, ``elements --first 0 --count 32``
for every block of elements, and ``assemble`` (writes ``greens.npy``). ``compare`` sets the
full-wave skull transfer function `B` of whatever elements have been simulated beside the
true skull's bent-ray one at the voxels (stage 0 of experiment 16), and writes ``compare.json``.

The head of the config and seed is sampled on a k-Wave grid of `--cells-per-pitch` cells per
element pitch (`data.volume.medium_grid_3d`, the skull effects of the config applied), finer
than the ray model's grid; the Green's functions are those of `fus.backends.fullwave3d` at the
voxel centres and the run's frequencies. Every output stores the config hash, seed, git
commit and arguments.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.io import provenance
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import (
    VolumeRunConfig,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    roi_grid,
    subject_medium_3d,
)
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.backends.config import KWaveConfig
from neurosim.fus.backends.fullwave3d import (
    build_plan_3d,
    element_spectra_3d,
    fullwave_greens_3d,
    reference_spectra_3d,
)
from neurosim.common.constants import C_REF
from neurosim.fus.backends.fullwave_plan import phase_error_bound
from neurosim.fus.greens3d import medium_greens_3d
from neurosim.fus.pulse import band_frequencies, pulse_spectrum
from neurosim.fus.reference3d import reference_greens_3d
from neurosim.head.generate import generate_head

# Measured run time of k-Wave's GPU solver on an Adroit A100, float32, lossless: 45.6 s for
# 1.4e7 padded points and about 1 400 steps (E-FUS-031), i.e. 2.3e-9 s per point-step. Used
# only for the printed estimate.
GPU_SECONDS_PER_POINT_STEP = 2.3e-9


def _device() -> str:
    """'gpu' when CuPy and a CUDA device are available, else 'cpu'."""
    try:
        import cupy  # noqa: PLC0415 - optional, only on GPU machines

        return "gpu" if cupy.cuda.runtime.getDeviceCount() > 0 else "cpu"
    except Exception:  # noqa: BLE001 - any CuPy or driver failure means no usable GPU
        return "cpu"


def _problem(args: argparse.Namespace):
    """Config, provenance, array, frequencies, voxel points, fine medium, k-Wave settings, plan."""
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    transducer = matrix_transducer(cfg)
    freqs = band_frequencies(transducer, cfg.frequencies.n_frequencies,
                             cfg.frequencies.truncation_db)
    points = cfg.voxels.grid().coords().reshape(-1, 3)
    head = generate_head(cfg.head, SeedTree(args.seed))
    grid = medium_grid_3d(cfg, transducer, transducer.pitch / args.cells_per_pitch)
    medium = subject_medium_3d(head, probe_frame(head, cfg), grid, cfg)
    kwave = KWaveConfig(cfl=args.cfl, dtype="float32", device=_device(),
                        max_recording_bytes=args.max_recording_mib * 2**20,
                        kspace_reference_speed=C_REF)
    plan = build_plan_3d(medium, transducer, points, freqs, kwave)
    return cfg, provenance(cfg, args.seed), transducer, freqs, points, medium, kwave, plan, head


def _simulated(out: Path, prov: dict, seed: int, n_elements: int):
    """Element spectra found in `out`: (spectra (nf, n_used, n_points), elements, tail levels)."""
    blocks, elements, tails = [], [], []
    for path in sorted(out.glob("elements_*.npz")):
        part = np.load(path)
        meta = json.loads(str(part["record"]))
        if (meta["config_hash"], meta["root_seed"]) != (prov["config_hash"], seed):
            raise ValueError(f"{path} comes from another config or seed")
        blocks.append(part["spectra"])
        elements.append(np.arange(meta["first"], meta["stop"]))
        tails.append(part["tail_level_db"])
    if not blocks:
        raise ValueError(f"no element spectra in {out}")
    elements = np.concatenate(elements)
    if np.unique(elements).size != elements.size or elements.max() >= n_elements:
        raise ValueError("element files overlap or name elements the array does not have")
    order = np.argsort(elements)
    return (np.concatenate(blocks, axis=1)[:, order], elements[order],
            np.concatenate(tails)[order])


def _save(path: Path, record: dict, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, record=json.dumps(record), **arrays)
    print(f"wrote {path}", flush=True)


def main(argv: list[str]) -> int:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("plan", "reference", "elements", "assemble", "compare"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cells-per-pitch", type=int, default=5)
    parser.add_argument("--cfl", type=float, default=0.3)
    parser.add_argument("--max-recording-mib", type=int, default=1024)
    parser.add_argument("--first", type=int, default=0, help="elements: first element")
    parser.add_argument("--count", type=int, default=32, help="elements: how many")
    args = parser.parse_args(argv)
    started = time.time()
    cfg, prov, transducer, freqs, points, medium, kwave, plan, head = _problem(args)
    out = Path(args.out_dir)
    record = {"config_hash": prov["config_hash"], "root_seed": args.seed,
              "git_commit": prov["git_commit"], "args": vars(args), "device": kwave.device}
    steps = plan.n_steps
    summary = {
        "grid_shape": list(plan.grid.shape), "spacing_m": plan.grid.spacing,
        "padded_points": plan.padded_points, "time_steps": steps, "dt_s": plan.dt,
        "points_per_wavelength": plan.points_per_wavelength,
        "snap_distance_m": plan.snap_distance, "medium_speed_range": plan.medium_speed_range,
        "phase_error_bound_rad": phase_error_bound(plan, plan.top_frequency,
                                                   kwave.kspace_reference_speed),
        "reference_shape": list(plan.reference_shape),
        "reference_simulations": len(plan.depth_groups),
        "n_shifts": int(plan.shifts.size), "n_depths": int(plan.depths.size),
        "gpu_seconds_per_element": GPU_SECONDS_PER_POINT_STEP * plan.padded_points * steps,
        "gpu_hours_all_elements": GPU_SECONDS_PER_POINT_STEP * plan.padded_points * steps
        * transducer.n_elements / 3600.0,
    }
    if args.step == "plan":
        for key, value in summary.items():
            print(f"  {key}: {value}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "plan.json").write_text(json.dumps({**record, **summary}, indent=1))
    elif args.step == "reference":
        spectra = reference_spectra_3d(plan, freqs, float(medium.alpha_power), kwave)
        _save(out / "reference.npz", {**record, "seconds": time.time() - started},
              spectra=spectra.astype(np.complex64))
    elif args.step == "elements":
        stop = min(args.first + args.count, transducer.n_elements)
        spectra = np.empty((freqs.size, stop - args.first, points.shape[0]), dtype=np.complex64)
        tails = np.empty(stop - args.first)
        for offset, element in enumerate(range(args.first, stop)):
            tick = time.time()
            spectra[:, offset], tails[offset] = element_spectra_3d(medium, plan, element, freqs,
                                                                   kwave)
            print(f"element {element}: {time.time() - tick:.1f} s, tail {tails[offset]:.1f} dB",
                  flush=True)
        _save(out / f"elements_{args.first:04d}.npz",
              {**record, "first": args.first, "stop": stop, "seconds": time.time() - started},
              spectra=spectra, tail_level_db=tails)
    elif args.step == "assemble":
        medium_spectra, elements, tails = _simulated(out, prov, args.seed, transducer.n_elements)
        if elements.size != transducer.n_elements:
            missing = np.setdiff1d(np.arange(transducer.n_elements), elements)
            raise ValueError(f"elements without a simulation: {missing[:20]}")
        reference = np.load(out / "reference.npz")["spectra"]
        greens = fullwave_greens_3d(plan, transducer, points, freqs, medium_spectra, reference,
                                    kwave)
        np.save(out / "greens.npy", greens)
        worst = float(tails.max())
        (out / "greens.json").write_text(json.dumps(
            {**record, **summary, "max_tail_level_db": worst,
             "tail_level_limit_db": kwave.max_tail_level_db}, indent=1))
        print(f"wrote {out / 'greens.npy'}; worst tail level {worst:.1f} dB", flush=True)
    else:
        medium_spectra, elements, tails = _simulated(out, prov, args.seed, transducer.n_elements)
        reference = np.load(out / "reference.npz")["spectra"]
        full_wave = fullwave_greens_3d(plan, transducer, points, freqs, medium_spectra,
                                       reference, kwave, elements)
        free_space = reference_greens_3d(transducer, points, freqs, C_REF)[:, elements]
        ray_grid = medium_grid_3d(cfg, transducer)
        ray_medium = subject_medium_3d(head, probe_frame(head, cfg), ray_grid, cfg)
        ray_bank = bent_ray3d_bank(ray_medium, transducer, roi_grid(cfg), cfg.bent_ray)
        ray = medium_greens_3d(ray_bank, points, freqs)[:, elements]
        b_full, b_ray = full_wave / free_space, ray / free_space
        weight = np.abs(pulse_spectrum(transducer, freqs))[:, None, None] ** 2 * np.abs(b_ray)**2
        phase = np.angle(b_full * np.conj(b_ray))
        ratio_db = 20.0 * np.log10(np.abs(b_full) / np.abs(b_ray))
        per_element = {
            int(e): {
                "rms_phase_rad": float(np.sqrt(np.average(phase[:, i]**2, weights=weight[:, i]))),
                "median_magnitude_ratio_db": float(np.median(ratio_db[:, i])),
                "magnitude_ratio_db_iqr": [float(v) for v in
                                           np.percentile(ratio_db[:, i], (25, 75))],
                "correlation": float(np.abs(np.vdot(b_ray[:, i], b_full[:, i]))
                                     / np.linalg.norm(b_ray[:, i]) / np.linalg.norm(b_full[:, i])),
                "tail_level_db": float(tails[i]),
                "finite": bool(np.all(np.isfinite(full_wave[:, i]))),
            } for i, e in enumerate(elements)}
        for element, row in per_element.items():
            print(f"element {element}: {row}", flush=True)
        (out / "compare.json").write_text(json.dumps({**record, **summary,
                                                      "elements": per_element}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Run the 3D simulator once and write its visual page: head, skull, CT, probe, wave, images.

Usage: ``python scripts/run_sim3d.py --config configs/sim3d_demo.yaml --seed 0
--out outputs/sim3d``. Writes ``run3d.h5`` (the image series with provenance),
``payload.json`` (everything the page draws) and ``sim3d.html`` (open it in a browser; it
needs no server). The physics is `neurosim.data.volume`; the page is `neurosim.viewer`.

``--page-only`` rebuilds the page from an earlier run in the same directory (its
``payload.json`` and ``run3d.h5``) without simulating again, after a change to the page or
to the imaging part of its payload.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.grid import Grid3D, ProbeFrame
from neurosim.common.io import load_bundle, provenance, save_bundle
from neurosim.common.seeding import SeedTree
from neurosim.ct.types import CtVolume
from neurosim.data.noise_lab import blood_patterns, sensor_bases, spontaneous_patterns
from neurosim.data.volume import (
    VolumeRunConfig,
    activation_courses,
    build_volume_scene,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    simulate_volume_trials,
)
from neurosim.head.ablations import apply_skull_effects
from neurosim.head.generate import generate_head
from neurosim.head.plane import sample_frame
from neurosim.head.types import VolumeMedium
from neurosim.viewer.export import render_html
from neurosim.viewer.scene3d import (
    SCENE3D_TEMPLATE_PATH,
    build_scene3d_payload,
    ct_payload,
    ct_skull_surface,
    imaging_payload,
    noise_lab_payload,
)

# The wavefronts are drawn from a medium thinned to every second node (1 mm on the default
# 0.5 mm grid): a display, 8 times cheaper than on the full grid.
_WAVE_STRIDE = 2
_N_WAVEFRONTS = 12


def thinned(medium: VolumeMedium, stride: int) -> VolumeMedium:
    """Every `stride`-th node of a volume medium along each axis."""
    take = (slice(None, None, stride),) * 3
    grid = medium.grid
    shape = medium.labels[take].shape
    maps = {
        name: getattr(medium, name)[take]
        for name in ("labels", "porosity", "hidden_c", "sound_speed", "density", "attenuation",
                     "cbv_baseline", "activation")
    }
    return replace(
        medium,
        grid=Grid3D(shape, grid.spacing * stride, grid.origin),
        blood_velocity=medium.blood_velocity[(slice(None), *take)],
        **maps,
    )


def main(argv: list[str]) -> int:
    """Run the 3D simulator from the command line; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="3D run config (configs/sim3d_*.yaml)")
    parser.add_argument("--seed", type=int, required=True, help="root seed of the run")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count() or 1,
        help="processes for the CT scan (default: every core; does not change the result)",
    )
    parser.add_argument(
        "--rebuild-scene", action="store_true",
        help="rebuild the whole page (scene, slice, CT, imaging) from the run saved in --out, "
        "regenerating the head but not the imaging (a few minutes)",
    )
    parser.add_argument(
        "--page-only", action="store_true",
        help="rebuild the page from the run already saved in --out, without simulating",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")

    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    tree = SeedTree(args.seed)
    out = Path(args.out)
    if args.page_only:
        rebuild_page(cfg, out)
        return 0
    if args.rebuild_scene:
        rebuild_scene(cfg, out, args.config)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    scene, extras = build_volume_scene(cfg, tree, n_workers=args.workers)
    trials = simulate_volume_trials(scene, cfg, tree)
    courses = activation_courses(
        scene.activation, scene.noise_floor, trials.amplitude, trials.cbv, trials.power_doppler
    )
    attrs = provenance(cfg, args.seed)
    arrays = {
        "time": trials.time,
        "label": trials.label,
        "amplitude": trials.amplitude,
        "cbv": trials.cbv,
        "cbv_baseline": scene.cbv_baseline,
        "activation": scene.activation,
        "brain_mask": scene.brain_mask,
        **{f"power_doppler/{k}": v for k, v in trials.power_doppler.items()},
        **{f"noise_floor/{k}": v for k, v in scene.noise_floor.items()},
        **{f"effective_frames/{k}": v for k, v in scene.effective_frames.items()},
    }
    for key, course in courses.items():
        print(f"  {key}: peak activated-region change {np.max(course):+.3f}")

    arrays["ct_hu"] = extras.ct.hu
    arrays.update(lab_arrays(scene, tree))
    payload = scene_payload(
        cfg, extras.head, extras.medium, extras.transducer, extras.ct,
        page_provenance(args.config, attrs, args.seed),
    )
    payload["imaging"] = imaging_from_bundle(cfg, scene.frame, arrays)
    save_bundle(out / "run3d.h5", arrays, attrs)
    print(f"simulated in {time.time() - start:.0f} s; saved {out / 'run3d.h5'}")
    write_page(out, payload)
    print(f"done in {time.time() - start:.0f} s")
    return 0


def lab_arrays(scene, tree: SeedTree) -> dict:
    """The noise lab's basis images (`data.noise_lab`), for the run bundle."""
    patterns = spontaneous_patterns(scene.brain_mask, tree)
    blood = blood_patterns(scene.cbv_baseline, scene.activation, patterns)
    out = {f"lab/truth/{name}": pattern.astype(np.float32) for name, pattern in blood.items()}
    for key, operator in scene.operators.items():
        for name, basis in sensor_bases(operator, blood, scene.cell_volume).items():
            out[f"lab/{key}/{name}"] = basis
    out["lab/noise_frames"] = np.array(scene.noise_frames)
    return out


def page_provenance(config: str, attrs: dict, seed: int) -> dict:
    """The provenance line of the page."""
    return {
        "config": str(Path(config)),
        "config_hash": attrs["config_hash"][:12],
        "seed": seed,
        "commit": attrs["git_commit"],
    }


def scene_payload(
    cfg: VolumeRunConfig,
    head,
    medium: VolumeMedium,
    transducer,
    ct: CtVolume,
    provenance_line: dict,
) -> dict:
    """The scene part of the page: head, probe, wavefronts, model slice, CT and its skull."""
    payload = build_scene3d_payload(
        head, thinned(medium, _WAVE_STRIDE), transducer, _N_WAVEFRONTS, provenance_line, ct
    )
    threshold = cfg.ct.hu_mapping.bone_threshold_hu
    payload["surfaces"].append(ct_skull_surface(ct.hu, ct.grid, None, threshold))
    payload["ct"] = ct_payload(ct.hu, ct.grid, threshold)
    return payload


def imaging_from_bundle(cfg: VolumeRunConfig, frame: ProbeFrame, arrays: dict) -> dict:
    """The imaging part of the page from the arrays of a run bundle."""
    keys = [name.split("/", 1)[1] for name in arrays if name.startswith("power_doppler/")]
    power_doppler = {key: arrays[f"power_doppler/{key}"] for key in keys}
    noise_floor = {key: arrays[f"noise_floor/{key}"] for key in keys}
    courses = activation_courses(
        arrays["activation"], noise_floor, arrays["amplitude"], arrays["cbv"], power_doppler
    )
    imaging = imaging_payload(
        frame, cfg.voxels.grid(), arrays["activation"], arrays["time"], arrays["label"],
        arrays["cbv"], power_doppler, noise_floor, courses,
    )
    imaging["acquisition"] = acquisition_summary(cfg)
    imaging["lab"] = noise_lab_payload(
        arrays, cfg.head.task.onsets, cfg.head.task.peak_fractional_change,
        cfg.n_frames / cfg.frame_rate, cfg.voxels.grid(),
    )
    return imaging


def acquisition_summary(cfg: VolumeRunConfig) -> dict:
    """The acquisition numbers the page's guide quotes."""
    transducer = matrix_transducer(cfg)
    return {
        "n_transmits": len(cfg.tilts_deg) ** 2,
        "max_tilt_deg": max(abs(t) for t in cfg.tilts_deg),
        "frame_rate": cfg.frame_rate,
        "n_frames": cfg.n_frames,
        "n_elements": transducer.n_elements,
        "center_frequency_mhz": transducer.center_frequency / 1e6,
        "image_interval": cfg.trials.image_interval,
    }


def write_page(out: Path, payload: dict) -> None:
    """Save the payload and the page built from it."""
    (out / "payload.json").write_text(json.dumps(payload), encoding="utf-8")
    page = out / "sim3d.html"
    page.write_text(render_html(payload, SCENE3D_TEMPLATE_PATH), encoding="utf-8")
    print(f"saved {page} ({page.stat().st_size / 2**20:.1f} MiB)")


def rebuild_page(cfg: VolumeRunConfig, out: Path) -> None:
    """Rebuild the imaging part of the page from a saved run (``--page-only``)."""
    payload = json.loads((out / "payload.json").read_text(encoding="utf-8"))
    arrays, _ = load_bundle(out / "run3d.h5")
    payload["imaging"] = imaging_from_bundle(cfg, _frame_of(payload), arrays)
    write_page(out, payload)


def rebuild_scene(cfg: VolumeRunConfig, out: Path, config: str) -> None:
    """Rebuild the whole page from a saved run without simulating the imaging again
    (``--rebuild-scene``): the head is regenerated from the run's seed, the CT read from the
    bundle, and the wavefronts and the model slice recomputed."""
    arrays, attrs = load_bundle(out / "run3d.h5")
    seed = int(attrs["root_seed"])
    head = generate_head(cfg.head, SeedTree(seed))
    frame = probe_frame(head, cfg)
    transducer = matrix_transducer(cfg)
    truth = sample_frame(head, frame, medium_grid_3d(cfg, transducer), head.materials)
    medium = apply_skull_effects(truth, cfg.effects)
    ct = CtVolume(hu=arrays["ct_hu"], grid=head.grid)
    payload = scene_payload(
        cfg, head, medium, transducer, ct, page_provenance(config, attrs, seed)
    )
    payload["imaging"] = imaging_from_bundle(cfg, frame, arrays)
    write_page(out, payload)


def _frame_of(payload: dict) -> ProbeFrame:
    """The probe frame stored in a page payload."""
    probe = payload["probe"]
    axes = np.asarray(probe["axes"])
    return ProbeFrame(
        tuple(v * 1e-3 for v in probe["origin_mm"]), tuple(axes[0]), tuple(axes[1]),
        tuple(axes[2]),
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Reconstruction methods on one subject, in the noise-free control (ROADMAP D-032 to D-034).

Usage: ``python scripts/recon3d_control.py --dir outputs/recon3d/seed0 [--prior-data
outputs/prior3d/dataset.npz]``, on the files of `scripts/export_operators3d.py`. Each
through-the-skull series is formed without measurement noise (`Y = A X`, A its true operator);
each method estimates the blood volume X from Y. Every estimate gets the panel of
`recon.metrics.reconstruction_panel` (D-034): R^2, map and rank correlation, half-maximum Dice,
peak and centroid error. Images and operators are in units of each voxel's noise floor
(`recon.control3d.Subject.problem`), the runs' blood-to-noise scale.

What each method may use: CT-guided methods use Y, the CT-predicted operator of the series
(`pred_<series>.npy`) and the CT; oracle rows use the true operator and are bounds, not
methods. Regularisation strengths are chosen by generalised cross-validation, from Y and the
operator alone; the sweep is scored against the truth and is labelled as such.

With ``--prior-data`` (the training volumes of `scripts/make_prior3d_dataset.py`, other heads)
it adds the Gaussian-prior MAP (`recon.volume_inverse.gaussian_map`), `N_COMPONENTS`
principal components of those volumes, with two data-only choices of the mismatch level: the
misfit of the Tikhonov solution with the same operator (`recon.volume_dps.mismatch_sigma`, the
rule D-033 set before any result) and the marginal likelihood of the images
(`evidence_variance`, on a grid around it; a rule chosen after the first results). And an
ablation without the CT: the same MAP for the uncorrected series with the no-skull operator,
times one gain fitted to the images (the skull's mean attenuation, from the data). And the
same MAP with the CT-predicted operator calibrated by one gain from the data
(`recon.volume_inverse.operator_gain`, D-034: that operator is two orders of magnitude too dim).

For each series with a CT-predicted operator it first prints how far that operator is from the
true one once a single gain is allowed (`recon.volume_inverse.operator_mismatch`: relative
error and row correlation), a diagnostic that uses the truth; saved as
``operator_mismatch.json``.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from neurosim.recon.control3d import load_subject
from neurosim.recon.volume_dps import mismatch_sigma
from neurosim.recon.volume_inverse import (
    Svd,
    evidence_variance,
    gaussian_map,
    gaussian_prior,
    gcv_alpha,
    nonnegative_tikhonov,
    operator_gain,
    operator_mismatch,
    svd,
    tikhonov,
)

ALPHAS = np.logspace(-12, 0, 49)
N_COMPONENTS = 100  # chosen before looking: well under the 4800 training volumes
SIGMA_GRID = np.logspace(-2, 2, 17)  # multiples of the Tikhonov misfit, for the evidence
SWEEP = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
COLUMNS = (
    ("r2", "R2", "+8.3f"),
    ("rank_correlation", "rank r", "+8.3f"),
    ("map_correlation", "map r", "+8.3f"),
    ("half_max_dice", "Dice", "8.2f"),
    ("peak_error_mm", "peak mm", "8.1f"),
    ("centroid_error_mm", "centr mm", "8.1f"),
)


def print_table(series: str, rows: dict[str, dict[str, float]]) -> None:
    """One line per method, the panel's columns first."""
    print(f"\n{series}")
    print("  " + " ".join(f"{title:>8s}" for _, title, _ in COLUMNS) + "  method")
    for name, panel in rows.items():
        print("  " + " ".join(f"{panel[k]:{f}}" for k, _, f in COLUMNS) + f"  {name}",
              flush=True)


def main(argv: list[str]) -> int:
    """Run every method and print the tables; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", required=True, help="output of export_operators3d.py")
    parser.add_argument("--prior-data", help="output of make_prior3d_dataset.py")
    args = parser.parse_args(argv)
    subject = load_subject(args.dir)
    prior = None
    if args.prior_data:
        prior = gaussian_prior(np.load(args.prior_data)["train"], N_COMPONENTS)

    def map_rows(
        rows: dict, label: str, operator: np.ndarray, decomposition: Svd, y: np.ndarray
    ) -> None:
        """The Gaussian-prior MAP rows of one model operator (nothing without a prior)."""
        if prior is None:
            return
        alpha = gcv_alpha(decomposition, y, ALPHAS)
        reference = mismatch_sigma(operator, y, tikhonov(decomposition, y, alpha))
        b = operator * subject.cell_volume
        rows[f"{label}: Gaussian-prior MAP, residual sigma {reference:.1e} (D-033 rule)"] = (
            subject.panel(gaussian_map(b, y, prior, reference**2))
        )
        variance = evidence_variance(b, y, prior, (reference * SIGMA_GRID) ** 2)
        rows[f"{label}: same, evidence sigma {np.sqrt(variance):.1e} (rule chosen later)"] = (
            subject.panel(gaussian_map(b, y, prior, variance))
        )

    results: dict[str, dict[str, dict[str, float]]] = {}
    mismatch: dict[str, dict[str, float]] = {}
    for series in ("skull_das", "skull_ct", "skull_true", "clean_das"):
        truth_op, y = subject.problem(series, f"op_{series}")
        rows = {"as beamformed, blood-to-noise": subject.panel(y)}
        true_svd = svd(truth_op)
        alpha = gcv_alpha(true_svd, y, ALPHAS)
        rows[f"oracle: Tikhonov, true operator (GCV alpha {alpha:.0e})"] = subject.panel(
            tikhonov(true_svd, y, alpha)
        )
        map_rows(rows, "oracle", truth_op, true_svd, y)
        if (subject.directory / f"pred_{series}.npy").exists():
            b, _ = subject.problem(series, f"pred_{series}")
            mismatch[series] = operator_mismatch(b, truth_op)
            print(
                f"\n{series}: CT-predicted against true operator [uses the truth], one gain "
                f"allowed: relative error {mismatch[series]['relative_error']:.3f}, row "
                f"correlation {mismatch[series]['row_correlation']:+.3f}, gain "
                f"{mismatch[series]['gain']:.3g}",
                flush=True,
            )
            b_svd = svd(b)
            alpha = gcv_alpha(b_svd, y, ALPHAS)
            rows[f"CT-guided: Tikhonov, CT-predicted operator (GCV alpha {alpha:.0e})"] = (
                subject.panel(tikhonov(b_svd, y, alpha))
            )
            rows["CT-guided: same, blood volume >= 0"] = subject.panel(
                nonnegative_tikhonov(b, y, alpha)
            )
            map_rows(rows, "CT-guided", b, b_svd, y)
            if prior is not None:
                calibrated = b * operator_gain(b * subject.cell_volume, y, prior.mean)
                map_rows(rows, "CT-guided, gain calibrated", calibrated, svd(calibrated), y)
            for a in SWEEP:
                rows[f"[tuned on truth] CT-predicted Tikhonov, alpha {a:.0e}"] = subject.panel(
                    tikhonov(b_svd, y, a)
                )
        if series == "skull_das":
            water, _ = subject.problem(series, "op_clean_das")  # same beamformer, same floor
            if prior is not None:
                gain = y.mean() / (water @ prior.mean).mean() / subject.cell_volume
                map_rows(rows, "no CT (ablation)", gain * water, svd(gain * water), y)
        results[series] = rows
        print_table(series, rows)
    out = subject.directory / "control_methods.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    (subject.directory / "operator_mismatch.json").write_text(
        json.dumps(mismatch, indent=1), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

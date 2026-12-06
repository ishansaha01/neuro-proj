"""Evaluation metrics of the reconstruction stage (README, stage 3). Pure functions on arrays.

All image metrics are invariant to a positive scaling of the images, so power
Doppler images (arbitrary units) and CBV reconstructions can be compared with the
same code. Run time is measured by `recon.experiment`, not here.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata
from scipy.stats import t as student_t

from neurosim.fus.pulse import pulse_spectrum
from neurosim.fus.types import GreensBank
from neurosim.recon.gauge import remove_gauge

# Relative ridge on the within-class covariance of the decoder, as a fraction of its
# mean eigenvalue: keeps the discriminant finite when a principal component has (almost)
# no within-class variance. Numerical safeguard, far below any real variance.
_COVARIANCE_RIDGE = 1.0e-6


def stratified_folds(labels: np.ndarray, n_folds: int, order: np.ndarray) -> np.ndarray:
    """Assign every trial to a cross-validation fold, balancing the classes.

    labels: class of each trial (two values), shape (n,).
    n_folds: number of folds; every class needs at least this many trials.
    order: a permutation of ``0 .. n - 1`` (from a seeded generator); trials are dealt
        to the folds in this order, class by class.

    Returns the fold index of each trial, int, shape (n,).
    """
    labels = np.asarray(labels)
    folds = np.empty(labels.shape[0], dtype=np.int64)
    for value in np.unique(labels):
        members = np.asarray(order)[labels[order] == value]
        if members.shape[0] < n_folds:
            raise ValueError(
                f"class {value} has {members.shape[0]} trials, fewer than {n_folds} folds"
            )
        folds[members] = np.arange(members.shape[0]) % n_folds
    return folds


def _pca_scores(
    train: np.ndarray, test: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray]:
    """Scores of the training and test trials on the leading principal components of the
    training trials (centred on the training mean); at most ``n_train - 2`` components."""
    mean = train.mean(axis=0)
    _, _, components = np.linalg.svd(train - mean, full_matrices=False)
    components = components[: min(n_components, train.shape[0] - 2)]
    return (train - mean) @ components.T, (test - mean) @ components.T


def _pca_lda_predict(
    train: np.ndarray, train_labels: np.ndarray, test: np.ndarray, n_components: int
) -> np.ndarray:
    """Fit PCA + two-class LDA on the training trials and classify the test trials."""
    scores, test_scores = _pca_scores(train, test, n_components)
    classes = np.unique(train_labels)
    centroids = np.stack([scores[train_labels == value].mean(axis=0) for value in classes])
    residuals = scores - centroids[np.searchsorted(classes, train_labels)]
    covariance = residuals.T @ residuals / (scores.shape[0] - classes.shape[0])
    covariance += (
        _COVARIANCE_RIDGE * np.trace(covariance) / covariance.shape[0] * np.eye(covariance.shape[0])
    )
    direction = np.linalg.solve(covariance, centroids[1] - centroids[0])
    threshold = 0.5 * (centroids[0] + centroids[1]) @ direction
    return classes[(test_scores @ direction > threshold).astype(int)]


def decoding_accuracy(
    images: np.ndarray, labels: np.ndarray, folds: np.ndarray, n_components: int
) -> float:
    """Cross-validated accuracy of decoding the task label from single images.

    A linear decoder after Norman et al. (2021, Neuron, "Single-trial decoding of
    movement intentions using functional ultrasound neuroimaging"), who classify
    power Doppler images with PCA followed by linear discriminant analysis: the
    training images are centred and projected on their leading principal
    components, a two-class LDA with pooled covariance and equal priors is fitted,
    and the held-out images are classified. Chance is 0.5 for balanced classes.

    images: one image per trial, shape (n, ...), any units.
    labels: task state of each trial (two values), shape (n,).
    folds: fold index of each trial (`stratified_folds`), shape (n,).
    n_components: principal components kept (at most ``n_train - 2``).

    Returns the fraction of trials classified correctly when held out.
    """
    features = np.asarray(images, dtype=np.float64).reshape(len(images), -1)
    labels = np.asarray(labels)
    correct = 0
    for fold in np.unique(folds):
        held_out = folds == fold
        predicted = _pca_lda_predict(
            features[~held_out], labels[~held_out], features[held_out], n_components
        )
        correct += int(np.sum(predicted == labels[held_out]))
    return correct / labels.shape[0]


def _r_squared(truth: np.ndarray, prediction: np.ndarray) -> float:
    """1 - (sum of squared errors) / (sum of squares of truth about its mean)."""
    residual = float(np.sum((truth - prediction) ** 2))
    total = float(np.sum((truth - truth.mean()) ** 2))
    return 1.0 - residual / total if total > 0.0 else float("nan")


def response_predictions(
    images: np.ndarray, response: np.ndarray, folds: np.ndarray, n_components: int
) -> np.ndarray:
    """Held-out predictions of the response decoder of `response_r2`, shape (n,)."""
    features = np.asarray(images, dtype=np.float64).reshape(len(images), -1)
    response = np.asarray(response, dtype=np.float64)
    predicted = np.empty_like(response)
    for fold in np.unique(folds):
        held_out = folds == fold
        scores, test_scores = _pca_scores(features[~held_out], features[held_out], n_components)
        design = np.column_stack((scores, np.ones(scores.shape[0])))
        coefficients, *_ = np.linalg.lstsq(design, response[~held_out], rcond=None)
        test_design = np.column_stack((test_scores, np.ones(test_scores.shape[0])))
        predicted[held_out] = test_design @ coefficients
    return predicted


def response_r2(
    images: np.ndarray, response: np.ndarray, folds: np.ndarray, n_components: int
) -> float:
    """Cross-validated R^2 of decoding the brain's response strength from single images.

    The continuous counterpart of `decoding_accuracy` (ROADMAP D-030): instead of the task
    label, a linear model predicts the true response at each image's time, so the delay of
    the hemodynamic response does not count against the decoder. On each fold the training
    images are projected on their leading principal components (as in `decoding_accuracy`)
    and a least-squares line from the component scores to the response is fitted; the
    held-out images are predicted. The score is R^2 of all held-out predictions pooled:
    1 is perfect, 0 is no better than predicting the mean response, and it can be negative.

    images: one image per trial, shape (n, ...); response: the true response strength of
    each trial (e.g. the fractional CBV change a(t)), shape (n,); folds: fold index per trial.
    """
    predicted = response_predictions(images, response, folds, n_components)
    return _r_squared(np.asarray(response, dtype=np.float64), predicted)


def reconstruction_outputs(
    images: np.ndarray, truth: np.ndarray, labels: np.ndarray, mask: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The held-out outputs of `reconstruction_r2`, each shape (n, n_mask_voxels): the true
    change from rest and the sensor's change mapped onto it (gain and offset of the
    training images)."""
    images = np.asarray(images, dtype=np.float64)[:, mask]
    truth = np.asarray(truth, dtype=np.float64)[:, mask]
    labels = np.asarray(labels)
    observed, expected = np.empty_like(truth), np.empty_like(truth)
    for fold in np.unique(folds):
        held_out = folds == fold
        rest = (~held_out) & (labels == 0)
        change = images - images[rest].mean(axis=0)
        true_change = truth - truth[rest].mean(axis=0)
        x, y = change[~held_out].ravel(), true_change[~held_out].ravel()
        gain, offset = np.polyfit(x, y, 1) if np.ptp(x) > 0 else (0.0, float(y.mean()))
        observed[held_out] = true_change[held_out]
        expected[held_out] = gain * change[held_out] + offset
    return observed, expected


def reconstruction_r2(
    images: np.ndarray,
    truth: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    folds: np.ndarray,
) -> float:
    """Cross-validated R^2 of each image's change from rest against the true change.

    How much of the true activity pattern the images explain (ROADMAP D-030). Both series
    are turned into changes from rest by subtracting their mean rest image (label 0); the
    sensor's change maps onto the truth's with one gain and one offset, fitted by least
    squares over the voxels inside `mask` of the training images, so the score rewards the
    pattern and not the units. The held-out images are predicted; R^2 is pooled over every
    held-out image and voxel in the mask: 1 for a perfect pattern, 0 for none.

    images, truth: shape (n, ...), the same shape; labels: 1 = task, 0 = rest, shape (n,);
    mask: bool, the image shape; folds: fold index per trial. The rest means are taken
    over the training images of each fold.
    """
    observed, expected = reconstruction_outputs(images, truth, labels, mask, folds)
    return _r_squared(observed.ravel(), expected.ravel())


def task_t_map(images: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Welch t statistic of task against rest images, pixel by pixel.

    images: shape (n, nz, nx); labels: 1 = task, 0 = rest, shape (n,).
    Returns shape (nz, nx); positive where the task images are brighter. A pixel
    without variance in either state gets 0.
    """
    task, rest = images[np.asarray(labels) == 1], images[np.asarray(labels) == 0]
    variance = task.var(axis=0, ddof=1) / task.shape[0] + rest.var(axis=0, ddof=1) / rest.shape[0]
    difference = task.mean(axis=0) - rest.mean(axis=0)
    statistic = np.zeros_like(difference, dtype=np.float64)
    np.divide(difference, np.sqrt(variance), out=statistic, where=variance > 0)
    return statistic


def dice_overlap(first: np.ndarray, second: np.ndarray) -> float:
    """Dice coefficient ``2 |A and B| / (|A| + |B|)`` of two boolean masks; 0 if both are empty."""
    first, second = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    total = first.sum() + second.sum()
    return float(2.0 * np.logical_and(first, second).sum() / total) if total > 0 else 0.0


def activation_dice(
    images: np.ndarray,
    labels: np.ndarray,
    activation: np.ndarray,
    brain_mask: np.ndarray,
    t_threshold: float,
    activation_threshold: float,
) -> float:
    """Overlap of the detected activation with the true one.

    Detected: brain pixels whose task-minus-rest Welch t statistic exceeds
    `t_threshold`. True: brain pixels whose activation pattern exceeds
    `activation_threshold`.

    images: shape (n, nz, nx); labels: shape (n,); activation: pattern in [0, 1],
    shape (nz, nx); brain_mask: bool, shape (nz, nx).
    """
    detected = (task_t_map(images, labels) > t_threshold) & brain_mask
    return dice_overlap(detected, (activation > activation_threshold) & brain_mask)


def cbv_correlation(estimate: np.ndarray, truth: np.ndarray, brain_mask: np.ndarray) -> float:
    """Mean over trials of the Pearson correlation of estimate and truth inside the brain.

    estimate, truth: shape (n, nz, nx); brain_mask: bool, shape (nz, nx).
    """
    correlations = [
        np.corrcoef(image[brain_mask], reference[brain_mask])[0, 1]
        for image, reference in zip(estimate, truth)
    ]
    return float(np.mean(correlations))


def activation_cnr(
    images: np.ndarray,
    labels: np.ndarray,
    activation: np.ndarray,
    brain_mask: np.ndarray,
    activation_threshold: float,
    reference_threshold: float,
) -> float:
    """Contrast-to-noise ratio of the task response in the truly activated region.

    Per image, the mean over the activated brain pixels (activation above
    `activation_threshold`) divided by the mean over the reference brain pixels
    (activation below `reference_threshold`), which removes global gain changes.
    The CNR is the task-minus-rest difference of that ratio over its pooled
    within-state standard deviation (a single-trial d-prime).

    Other arguments as for `activation_dice`. Returns a dimensionless number; 0
    means no detectable response.
    """
    active = (activation > activation_threshold) & brain_mask
    reference = (activation < reference_threshold) & brain_mask
    if not active.any() or not reference.any():
        raise ValueError("the activated or the reference region is empty")
    ratio = images[:, active].mean(axis=1) / images[:, reference].mean(axis=1)
    task, rest = ratio[np.asarray(labels) == 1], ratio[np.asarray(labels) == 0]
    pooled = np.sqrt(
        ((task.shape[0] - 1) * task.var(ddof=1) + (rest.shape[0] - 1) * rest.var(ddof=1))
        / (task.shape[0] + rest.shape[0] - 2)
    )
    return float((task.mean() - rest.mean()) / pooled)


def interval_coverage(samples: np.ndarray, truth: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Fraction of true values inside central intervals built from posterior samples.

    For `K` samples with mean `m` and standard deviation `s` (ddof 1) the interval
    at nominal level `p` is ``m +- t_{K-1}((1 + p) / 2) * s * sqrt(1 + 1 / K)``: the
    Student prediction interval for one more draw from the same Gaussian. If the
    truth is such a draw (a calibrated Gaussian posterior) the coverage equals `p`
    exactly for any ``K >= 2``, so a handful of samples suffices; for non-Gaussian
    posteriors it is approximate, which is why the caller passes values in the
    prior's model space, where CBV is closest to Gaussian.

    samples: posterior samples, shape (K, ...), K >= 2.
    truth: true values, shape (...).
    levels: nominal levels in (0, 1), shape (n_levels,).

    Returns the empirical coverage at each level, shape (n_levels,).
    """
    samples = np.asarray(samples, dtype=np.float64)
    n_samples = samples.shape[0]
    if n_samples < 2:
        raise ValueError("coverage needs at least two posterior samples")
    spread = samples.std(axis=0, ddof=1) * np.sqrt(1.0 + 1.0 / n_samples)
    deviation = np.abs(np.asarray(truth, dtype=np.float64) - samples.mean(axis=0))
    quantiles = student_t.ppf(0.5 * (1.0 + np.asarray(levels, dtype=np.float64)), n_samples - 1)
    return np.array([np.mean(deviation <= quantile * spread) for quantile in quantiles])


def delay_error(
    estimate: np.ndarray, truth: np.ndarray, element_x: np.ndarray, gauge: str
) -> float:
    """Rms difference of two delay profiles after removing the gauge directions [s].

    estimate, truth: per-element delays [s], shape (n_elements,).
    element_x: lateral element positions [m], shape (n_elements,).
    gauge: "mean" or "mean_tilt" (`recon.gauge`).
    """
    residual = remove_gauge(np.asarray(estimate) - np.asarray(truth), element_x, gauge)
    return float(np.sqrt(np.mean(residual**2)))


def map_correlation(estimate: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    """Pearson correlation of two maps over the pixels of a mask.

    estimate, truth: shape (nz, nx); mask: bool, shape (nz, nx). Invariant to a
    positive scaling and an offset of either map; 0 if either map is constant.
    """
    first, second = np.asarray(estimate)[mask], np.asarray(truth)[mask]
    if first.std() == 0.0 or second.std() == 0.0:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def rank_correlation(estimate: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    """Spearman correlation of two maps over the voxels of a mask: is the order of bright and
    dim voxels right, whatever their amplitudes. Any map shape; 0 if either map is constant."""
    first = rankdata(np.asarray(estimate)[mask])
    second = rankdata(np.asarray(truth)[mask])
    return map_correlation(first, second, np.ones(first.shape, dtype=bool))


def peak_distance(
    estimate: np.ndarray, truth: np.ndarray, mask: np.ndarray, spacing: float
) -> float:
    """Distance between the brightest voxels of two maps within a mask [m].

    estimate, truth: maps of one shape (any number of axes); spacing: voxel side [m].
    """
    def peak(values: np.ndarray) -> np.ndarray:
        masked = np.where(mask, values, -np.inf)
        return np.array(np.unravel_index(np.argmax(masked), masked.shape), dtype=np.float64)

    return float(spacing * np.linalg.norm(peak(np.asarray(estimate)) - peak(np.asarray(truth))))


def centroid_distance(
    estimate: np.ndarray, truth: np.ndarray, mask: np.ndarray, spacing: float
) -> float:
    """Distance between the centroids of the positive parts of two maps within a mask [m];
    infinite if a map has no positive voxel. spacing: voxel side [m]."""
    def centroid(values: np.ndarray) -> np.ndarray:
        weight = np.clip(np.where(mask, values, 0.0), 0.0, None)
        if weight.sum() <= 0.0:
            return np.full(weight.ndim, np.inf)
        grids = np.indices(weight.shape, dtype=np.float64)
        return np.array([(g * weight).sum() / weight.sum() for g in grids])

    offset = centroid(np.asarray(estimate)) - centroid(np.asarray(truth))
    return float(spacing * np.linalg.norm(offset))


def task_change_map(images: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean task image minus mean rest image: shape of one image."""
    labels = np.asarray(labels)
    return np.asarray(images, dtype=np.float64)[labels == 1].mean(axis=0) - np.asarray(
        images, dtype=np.float64
    )[labels == 0].mean(axis=0)


def map_roughness(change_map: np.ndarray) -> float:
    """Voxel-scale texture of a map: the mean squared difference of neighbouring voxels,
    summed over the axes, over the map's mean square (dimensionless; 0 for a constant map).
    Over the whole map, since differences need whole neighbourhoods."""
    values = np.asarray(change_map, dtype=np.float64)
    steps = sum(np.mean(np.diff(values, axis=axis) ** 2) for axis in range(values.ndim))
    return float(steps / np.mean(values**2))


def image_spread(images: np.ndarray, labels: np.ndarray) -> float:
    """How much the task images vary about their mean, relative to the response: the RMS
    deviation of the task images from the task mean over the RMS of `task_change_map`."""
    images = np.asarray(images, dtype=np.float64)
    task = images[np.asarray(labels) == 1]
    deviation = np.sqrt(np.mean((task - task.mean(axis=0)) ** 2))
    return float(deviation / np.sqrt(np.mean(task_change_map(images, labels) ** 2)))


# Fraction of the true change's maximum that delimits the response region of the rank
# correlation. A choice made before looking at any method's rank score.
RESPONSE_REGION = 0.1

# FSC level at which a map's structure stops agreeing with a known reference: 0.5, the
# criterion for a map against a model (Rosenthal and Henderson 2003, J. Mol. Biol. 333:721;
# their 0.143 is for two independent half-maps, not for a map against the truth).
FSC_THRESHOLD = 0.5

# SSIM's Gaussian window [voxels] and constants K1, K2 (Wang, Bovik, Sheikh and Simoncelli
# 2004, IEEE Trans. Image Process. 13:600, section III-C), used unchanged in 3D.
SSIM_WINDOW = 1.5
SSIM_CONSTANTS = (0.01, 0.03)


class FourierShells(NamedTuple):
    """Two sets of volumes compared shell by shell in spatial frequency (`fourier_shells`)."""

    frequency: np.ndarray  # shell centre [cycles/m], shape (n_shells,)
    correlation: np.ndarray  # Fourier shell correlation, shape (n_shells,)
    power_ratio: np.ndarray  # estimate's power over the truth's, shape (n_shells,)


def fourier_shells(estimate: np.ndarray, truth: np.ndarray, spacing: float) -> FourierShells:
    """Fourier shell correlation and power ratio of an estimate against the truth.

    Both are Fourier transformed over their last three axes; leading axes (images) are
    pooled, every shell summing over them. Shell k holds the frequencies whose magnitude
    rounds to k times `1 / (n * spacing)`, n the shortest side, for k = 1 .. n // 2 (the
    mean, k = 0, is left out). In each shell

        correlation = Re sum(E conj(T)) / sqrt(sum |E|^2 sum |T|^2)

    (van Heel and Schatz 2005, J. Struct. Biol. 151:250): 1 when the estimate has the
    truth's pattern at that scale whatever its amplitude, about 0 for an unrelated one;
    and power_ratio = sum |E|^2 / sum |T|^2, above 1 when the estimate has too much
    structure at that scale (texture, noise) and below 1 when too little (blur). A shell
    where either has no power gets NaN.

    estimate, truth: shape (..., nx, ny, nz), the same; spacing: voxel side [m].
    """
    estimate = np.asarray(estimate, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if estimate.shape != truth.shape or estimate.ndim < 3:
        raise ValueError(f"volumes of shapes {estimate.shape} and {truth.shape}")
    spatial = estimate.shape[-3:]
    step = 1.0 / (min(spatial) * spacing)
    radius = np.sqrt(sum(f**2 for f in np.meshgrid(
        *(np.fft.fftfreq(n, spacing) for n in spatial), indexing="ij")))
    shell = np.rint(radius / step).astype(np.int64).ravel()
    axes = (-3, -2, -1)
    e, t = np.fft.fftn(estimate, axes=axes), np.fft.fftn(truth, axes=axes)
    n_shells = min(spatial) // 2

    def per_shell(values: np.ndarray) -> np.ndarray:
        pooled = values.reshape(-1, radius.size).sum(axis=0)
        return np.bincount(shell, weights=pooled, minlength=n_shells + 1)[1:n_shells + 1]

    cross = per_shell(np.real(e * np.conj(t)))
    power_e, power_t = per_shell(np.abs(e) ** 2), per_shell(np.abs(t) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.where(power_e * power_t > 0, cross / np.sqrt(power_e * power_t), np.nan)
        ratio = np.where(power_e * power_t > 0, power_e / power_t, np.nan)
    return FourierShells(step * np.arange(1, n_shells + 1), correlation, ratio)


def fsc_resolution(shells: FourierShells, threshold: float = FSC_THRESHOLD) -> float:
    """The finest scale down to which an estimate's structure agrees with the truth [m].

    The period `1 / f` where the shell correlation first falls below `threshold`, with f
    interpolated linearly between the shells either side; a NaN shell counts as below.
    If no shell falls below, the period of the finest shell (the grid's limit); if the
    first shell is already below, infinity (no scale agrees).
    """
    below = np.flatnonzero(~(shells.correlation >= threshold))
    if below.size == 0:
        return float(1.0 / shells.frequency[-1])
    first = int(below[0])
    if first == 0:
        return float("inf")
    above, under = shells.correlation[first - 1], shells.correlation[first]
    f0, f1 = shells.frequency[first - 1], shells.frequency[first]
    crossing = f1 if np.isnan(under) else f0 + (above - threshold) / (above - under) * (f1 - f0)
    return float(1.0 / crossing)


def structural_similarity(
    estimate: np.ndarray, truth: np.ndarray, mask: np.ndarray, data_range: float
) -> float:
    """Mean structural similarity (SSIM) of an estimate with the truth over the voxels of a mask.

    The index of Wang et al. 2004 (`SSIM_WINDOW`, `SSIM_CONSTANTS`) with its local means,
    variances and covariance taken over a Gaussian window in 3D (population moments,
    `scipy.ndimage.gaussian_filter`, edges reflected) and C_i = (K_i data_range)^2. At
    each voxel it multiplies the agreement of the local means, of the local contrasts and
    the local correlation, so unlike a voxel-wise error it scores the local 3D pattern: blur
    and voxel texture both lower it. 1 for identical volumes. Not invariant to gain or
    offset: calibrate the estimate to the truth's units first.

    estimate, truth: shape (..., nx, ny, nz), the same; leading axes (images) are averaged
    over. mask: bool, shape (nx, ny, nz). data_range: the truth's range of values.
    """
    x = np.asarray(estimate, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    sigma = (0.0,) * (x.ndim - 3) + (SSIM_WINDOW,) * 3
    local = lambda v: ndimage.gaussian_filter(v, sigma, mode="reflect")  # noqa: E731
    mx, my = local(x), local(y)
    vx, vy, cxy = local(x * x) - mx**2, local(y * y) - my**2, local(x * y) - mx * my
    c1, c2 = ((k * data_range) ** 2 for k in SSIM_CONSTANTS)
    index = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return float(index[..., np.asarray(mask, dtype=bool)].mean())


def reconstruction_volumes(
    images: np.ndarray, truth: np.ndarray, labels: np.ndarray, mask: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`reconstruction_outputs` as volumes (zero outside `mask`), shape (n, nx, ny, nz)
    each: the true change from rest, and the sensor's held-out change mapped onto it."""
    observed, expected = reconstruction_outputs(images, truth, labels, mask, folds)
    volumes = np.zeros((2, len(observed), *np.shape(mask)))
    volumes[0][:, mask], volumes[1][:, mask] = observed, expected
    return volumes[0], volumes[1]


def map_panel(
    estimate_map: np.ndarray, true_map: np.ndarray, mask: np.ndarray, spacing: float
) -> dict[str, float]:
    """The columns of `reconstruction_panel` that need only a change map, not images:
    ``map_correlation``, ``rank_correlation``, ``half_max_dice``, ``peak_error_mm``,
    ``centroid_error_mm`` and ``roughness`` (defined there).

    estimate_map, true_map: one shape; mask: bool, that shape; spacing: voxel side [m].
    """
    true_region = (true_map > 0.5 * true_map[mask].max()) & mask
    response_region = (true_map > RESPONSE_REGION * true_map[mask].max()) & mask
    return {
        "map_correlation": map_correlation(estimate_map, true_map, mask),
        "rank_correlation": rank_correlation(estimate_map, true_map, response_region),
        "half_max_dice": half_maximum_dice(estimate_map, true_region, mask, 0.5),
        "peak_error_mm": 1e3 * peak_distance(estimate_map, true_map, mask, spacing),
        "centroid_error_mm": 1e3 * centroid_distance(estimate_map, true_map, mask, spacing),
        "roughness": map_roughness(estimate_map),
    }


def reconstruction_panel(
    images: np.ndarray,
    truth: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    folds: np.ndarray,
    spacing: float,
) -> dict[str, float]:
    """The reconstruction scores side by side (ROADMAP D-034): no single one is the headline.

    - ``r2``: `reconstruction_r2`, amplitude and pattern of every image (squared error, so it
      favours cautious, smooth estimates).
    - ``map_correlation``: Pearson correlation of the task-minus-rest maps over the mask.
    - ``rank_correlation``: Spearman correlation of the maps inside the true response region
      (true change above `RESPONSE_REGION` of its maximum): is the order of strong and weak
      response right, whatever the amplitudes. Not over the whole mask: most brain voxels
      have exactly zero true change, and the order of an estimate's values among those ties
      is noise, which caps a perfect estimate near 0.7 (seen on the 3D subject, D-034).
    - ``half_max_dice``: overlap of the map above half its maximum with the truth's.
    - ``peak_error_mm``, ``centroid_error_mm``: localisation of the response.
    - ``roughness``: `map_roughness` of the estimate's map (the truth's for comparison is
      `map_roughness(task_change_map(truth, labels))`).
    - ``image_spread``: `image_spread` of the estimate (likewise).
    - 3D structure (ROADMAP D-036), on `reconstruction_volumes` (the calibrated held-out
      changes R^2 scores), for the task-minus-rest map (``map_``) and pooled over every
      image (``frames_``):
      ``fsc_map_mm``, ``fsc_frames_mm``: `fsc_resolution` of `fourier_shells`, the finest
      scale with the truth's pattern (smaller is better; the grid's limit is about
      2 spacings, infinity if no scale agrees);
      ``ssim_map``, ``ssim_frames``: `structural_similarity` over the mask, with the
      truth's range of values.

    images, truth: (n, ...) of one shape; labels, folds: (n,); mask: bool, image shape;
    spacing: voxel side [m].
    """
    observed, expected = reconstruction_volumes(images, truth, labels, mask, folds)
    observed_map, expected_map = task_change_map(observed, labels), task_change_map(expected, labels)
    return {
        "r2": _r_squared(observed[:, mask].ravel(), expected[:, mask].ravel()),
        **map_panel(task_change_map(images, labels), task_change_map(truth, labels), mask,
                    spacing),
        "image_spread": image_spread(images, labels),
        "fsc_map_mm": 1e3 * fsc_resolution(fourier_shells(expected_map, observed_map, spacing)),
        "fsc_frames_mm": 1e3 * fsc_resolution(fourier_shells(expected, observed, spacing)),
        "ssim_map": structural_similarity(
            expected_map, observed_map, mask, float(np.ptp(observed_map[mask]))),
        "ssim_frames": structural_similarity(
            expected, observed, mask, float(np.ptp(observed[:, mask]))),
    }


def half_maximum_dice(
    estimate: np.ndarray, truth_region: np.ndarray, mask: np.ndarray, fraction: float
) -> float:
    """Dice overlap of the region where a map exceeds a fraction of its maximum with a true region.

    Detected: pixels of `mask` where `estimate > fraction * max(estimate over mask)`;
    nothing is detected if that maximum is not positive.

    estimate: shape (nz, nx); truth_region, mask: bool, shape (nz, nx); fraction in (0, 1).
    """
    mask = np.asarray(mask, dtype=bool)
    peak = float(np.max(np.asarray(estimate)[mask]))
    if peak <= 0.0:
        return 0.0
    detected = (np.asarray(estimate) > fraction * peak) & mask
    return dice_overlap(detected, np.asarray(truth_region, dtype=bool) & mask)


def map_cnr(estimate: np.ndarray, active: np.ndarray, reference: np.ndarray) -> float:
    """Spatial contrast-to-noise ratio of a response map.

    `(mean over the active region - mean over the reference region) / standard
    deviation over the reference region` (ddof 1): how far the true activation
    stands out of the map's own fluctuation where nothing is activated.

    estimate: shape (nz, nx); active, reference: bool regions, shape (nz, nx).
    """
    active, reference = np.asarray(active, dtype=bool), np.asarray(reference, dtype=bool)
    if not active.any() or reference.sum() < 2:
        raise ValueError("the activated region is empty or the reference region too small")
    values = np.asarray(estimate, dtype=np.float64)
    return float(
        (values[active].mean() - values[reference].mean()) / values[reference].std(ddof=1)
    )


def bank_delays(bank: GreensBank) -> tuple[np.ndarray, np.ndarray]:
    """Group delay and band-averaged amplitude of every element-node pair of a bank.

    For `B = a exp(+i 2 pi f eps)` the product of neighbouring frequency samples
    has the phase `2 pi df eps` whatever the carrier phase; the delay is the phase
    of the sum of these products over frequency divided by `2 pi df` (the estimate
    of `fus.screen.fit_phase_screen`, kept per pair instead of averaged over the
    points). The amplitude is the mean of `|B|` weighted by the two-way pulse spectrum.

    Returns `(excess_delay [s], amplitude)`, float64, shape (n_elements, n_nodes) each;
    the delay is relative to the reference medium and unambiguous within `+-1 / (2 df)`.
    """
    values = bank.B.reshape(*bank.B.shape[:2], -1)
    weights = pulse_spectrum(bank.transducer, bank.freqs)
    weights = weights / weights.sum()
    lag_products = np.zeros(values.shape[1:], dtype=np.complex128)
    amplitude = np.zeros(values.shape[1:])
    for f in range(values.shape[0]):
        amplitude += weights[f] * np.abs(values[f])
        if f + 1 < values.shape[0]:
            lag_products += values[f + 1].astype(np.complex128) * np.conj(values[f])
    frequency_step = (bank.freqs[-1] - bank.freqs[0]) / (bank.freqs.shape[0] - 1)
    return np.angle(lag_products) / (2.0 * np.pi * frequency_step), amplitude


def weighted_delay_rms(difference: np.ndarray, weight: np.ndarray, gauge: str) -> float:
    """Weighted rms of a delay difference over element-node pairs after removing a gauge [s].

    difference, weight: shape (n_elements, n_nodes). gauge: "common" removes the
    weighted mean over all pairs (a delay common to everything, which shifts the
    image in range and changes no focus); "node" removes the weighted mean over
    the elements of every node (a delay common to all elements at one field point,
    which moves that point's echo in range without defocusing it): what is left is
    the focusing error proper.
    """
    if gauge == "common":
        residual = difference - (weight * difference).sum() / weight.sum()
    elif gauge == "node":
        total = weight.sum(axis=0)
        mean = np.divide(
            (weight * difference).sum(axis=0), total, out=np.zeros_like(total), where=total > 0
        )
        residual = difference - mean
    else:
        raise ValueError(f"unknown gauge {gauge!r}")
    return float(np.sqrt((weight * residual**2).sum() / weight.sum()))


def travel_time_error(model_bank: GreensBank, true_bank: GreensBank, gauge: str) -> float:
    """Amplitude-weighted rms one-way travel-time error of a model bank [s].

    The difference of the two banks' group delays (`bank_delays`) over the
    element-node pairs to which both banks give amplitude, weighted by the true
    amplitude (pairs the true medium barely reaches carry no signal and no
    weight), after removing the gauge (`weighted_delay_rms`).
    """
    model_delay, model_amplitude = bank_delays(model_bank)
    true_delay, true_amplitude = bank_delays(true_bank)
    weight = true_amplitude * (model_amplitude > 0.0)
    return weighted_delay_rms(model_delay - true_delay, weight, gauge)


def operator_agreement(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """How well a predicted power Doppler operator matches the true one, up to one gain.

    truth, prediction: operators, shape (n_pixels, n_sources); row p is how pixel p
        responds to a unit source at every source point (its point-spread function).

    Returns:
        gain_db: 10 log10 of the least-squares gain g that scales the prediction onto the
            truth [dB] (power operators, so 10 log10); positive when the prediction is too dim.
        shape_error: ||truth - g prediction|| / ||truth|| (Frobenius) after that one gain.
        psf_correlation: mean Pearson correlation of matching rows, over the rows that are
            constant in neither operator (docs/PLAN-skull-speed.md section 2; E-DATA-016).
    """
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError(f"operators of shapes {truth.shape} and {prediction.shape}")
    gain = np.sum(truth * prediction) / np.sum(prediction * prediction)
    shape_error = np.linalg.norm(truth - gain * prediction) / np.linalg.norm(truth)
    centred_truth = truth - truth.mean(axis=1, keepdims=True)
    centred_prediction = prediction - prediction.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centred_truth, axis=1) * np.linalg.norm(centred_prediction, axis=1)
    kept = norms > 0.0
    if not kept.any():
        raise ValueError("every row is constant in one of the operators")
    correlation = np.sum(centred_truth * centred_prediction, axis=1)[kept] / norms[kept]
    return {
        "gain_db": float(10.0 * np.log10(gain)),
        "shape_error": float(shape_error),
        "psf_correlation": float(correlation.mean()),
    }


def non_finite_reason(arrays: dict[str, np.ndarray]) -> str | None:
    """Why a method's output cannot be scored: a description of its non-finite values, or None.

    arrays: the named arrays a method produced. Returns for example
    ``"images: 3072 of 122880 values not finite (3072 NaN, 0 infinite)"``, or None
    when every value of every array is finite.
    """
    reasons = []
    for name, values in arrays.items():
        values = np.asarray(values)
        n_nan = int(np.isnan(values).sum())
        n_infinite = int(np.isinf(values).sum())
        if n_nan + n_infinite:
            reasons.append(
                f"{name}: {n_nan + n_infinite} of {values.size} values not finite "
                f"({n_nan} NaN, {n_infinite} infinite)"
            )
    return "; ".join(reasons) or None

"""Evaluation metrics of the reconstruction stage (README, stage 3). Pure functions on arrays.

All image metrics are invariant to a positive scaling of the images, so power
Doppler images (arbitrary units) and CBV reconstructions can be compared with the
same code. Run time is measured by `recon.experiment`, not here.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from scipy.stats import t as student_t

from neurosim.data.noise_lab import trailing_mean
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


def contiguous_folds(n: int, n_folds: int) -> np.ndarray:
    """Folds that keep time together: trials in time order are cut into `n_folds` runs of
    (nearly) equal length, fold k holding the k-th run (ROADMAP D-039).

    Returns the fold index of each trial, int, shape (n,).
    """
    if n < n_folds:
        raise ValueError(f"{n} trials, fewer than {n_folds} folds")
    return (np.arange(n) * n_folds) // n


def _training_trials(folds: np.ndarray, fold: int, purge: int) -> np.ndarray:
    """Trials a decoder may train on when `fold` is held out: every other trial, less those
    within `purge` trials (in time order) of a held-out one. `purge = 0` is plain
    cross-validation. With decoders that look back over several images, a training trial
    next to a held-out one shares input images with it; purging removes them.
    """
    held_out = folds == fold
    near = held_out.copy()
    for shift in range(1, purge + 1):
        near[shift:] |= held_out[:-shift]
        near[:-shift] |= held_out[shift:]
    return ~near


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
    images: np.ndarray,
    response: np.ndarray,
    folds: np.ndarray,
    n_components: int,
    purge: int = 0,
) -> np.ndarray:
    """Held-out predictions of the response decoder of `response_r2`, shape (n,)."""
    features = np.asarray(images, dtype=np.float64).reshape(len(images), -1)
    response = np.asarray(response, dtype=np.float64)
    predicted = np.empty_like(response)
    for fold in np.unique(folds):
        held_out = folds == fold
        train = _training_trials(folds, fold, purge)
        scores, test_scores = _pca_scores(features[train], features[held_out], n_components)
        design = np.column_stack((scores, np.ones(scores.shape[0])))
        coefficients, *_ = np.linalg.lstsq(design, response[train], rcond=None)
        test_design = np.column_stack((test_scores, np.ones(test_scores.shape[0])))
        predicted[held_out] = test_design @ coefficients
    return predicted


def response_r2(
    images: np.ndarray,
    response: np.ndarray,
    folds: np.ndarray,
    n_components: int,
    purge: int = 0,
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
    each trial (e.g. the fractional CBV change a(t)), shape (n,); folds: fold index per trial;
    purge: trials on each side of a held-out trial kept out of training (`_training_trials`;
    needs trials in time order).
    """
    predicted = response_predictions(images, response, folds, n_components, purge)
    return _r_squared(np.asarray(response, dtype=np.float64), predicted)


def filtered_response_r2(
    images: np.ndarray,
    response: np.ndarray,
    folds: np.ndarray,
    n_components: int,
    n_taps: int,
    purge: int = 0,
) -> float:
    """Cross-validated R^2 of decoding the current response from the last `n_taps` images,
    without the lag of a trailing average (ROADMAP D-038).

    A trailing average of images follows the average of the response over its window, so a
    decoder of the current response from it is capped below 1 even without noise (0.876 for
    5 images on the block design, change log 4 Dec). Here the images are kept apart and the
    decoder has two linear stages, fitted on the training images of each fold:

    1. a spatial readout: the principal components and least-squares line of `response_r2`,
       fitted on the *trailing means* of the training images (their speckle is averaged
       down, so the pattern is found as well as the averaged decoder finds it), then applied
       to every single image, which gives one number per image;
    2. a temporal filter: a least-squares line from the readouts of the current image and
       the `n_taps - 1` before it (the first image repeated before the start) to the
       current response.

    With no noise stage 2 puts all its weight on the current image and the score is 1; with
    much noise it approaches equal weights, the trailing average. Only images up to the
    current one enter a prediction. As for the trailing average, the earlier images of a
    held-out image may be training images: their pixels are inputs, never their responses.

    images: one image per trial **in time order**, shape (n, ...); response, folds: as in
    `response_r2`; n_taps: images the filter spans (1 = `response_r2`); purge: as in
    `response_r2` (`n_taps - 1` leaves no image shared between training and held-out inputs).
    """
    features = np.asarray(images, dtype=np.float64).reshape(len(images), -1)
    response = np.asarray(response, dtype=np.float64)
    averaged = trailing_mean(features, n_taps)
    lags = np.maximum(np.arange(len(features))[:, None] - np.arange(n_taps)[None, :], 0)
    predicted = np.empty_like(response)
    for fold in np.unique(folds):
        held_out = folds == fold
        train = _training_trials(folds, fold, purge)
        scores, single_scores = _pca_scores(averaged[train], features, n_components)
        design = np.column_stack((scores, np.ones(scores.shape[0])))
        readout_weights, *_ = np.linalg.lstsq(design, response[train], rcond=None)
        readout = single_scores @ readout_weights[:-1] + readout_weights[-1]
        taps = np.column_stack((readout[lags], np.ones(len(readout))))
        filter_weights, *_ = np.linalg.lstsq(taps[train], response[train], rcond=None)
        predicted[held_out] = taps[held_out] @ filter_weights
    return _r_squared(response, predicted)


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


# Fraction of the true change's maximum that delimits the response region of the rank
# correlation. A choice made before looking at any method's rank score.
RESPONSE_REGION = 0.1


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

    images, truth: (n, ...) of one shape; labels, folds: (n,); mask: bool, image shape;
    spacing: voxel side [m].
    """
    estimate_map, true_map = task_change_map(images, labels), task_change_map(truth, labels)
    true_region = (true_map > 0.5 * true_map[mask].max()) & mask
    response_region = (true_map > RESPONSE_REGION * true_map[mask].max()) & mask
    return {
        "r2": reconstruction_r2(images, truth, labels, mask, folds),
        "map_correlation": map_correlation(estimate_map, true_map, mask),
        "rank_correlation": rank_correlation(estimate_map, true_map, response_region),
        "half_max_dice": half_maximum_dice(estimate_map, true_region, mask, 0.5),
        "peak_error_mm": 1e3 * peak_distance(estimate_map, true_map, mask, spacing),
        "centroid_error_mm": 1e3 * centroid_distance(estimate_map, true_map, mask, spacing),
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

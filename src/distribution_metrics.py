"""Sample-based comparisons of multivariate predictive distributions."""

import math
from collections.abc import Iterator

import numpy as np
from scipy.spatial.distance import cdist, pdist


def sliced_wasserstein(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    n_projections: int = 128,
    seed: int = 0,
) -> float:
    """Return sliced W2 for finite (draws, features) arrays, using seeded directions.

    Projected empirical W2 distances are exact, including unequal sample counts.
    Scale features with training statistics before calling when units differ.
    """
    if np.iscomplexobj(samples) or np.iscomplexobj(reference):
        raise ValueError("samples and reference must be real-valued")
    values, target = (
        np.asarray(samples, dtype=float),
        np.asarray(reference, dtype=float),
    )
    if (
        values.ndim != 2
        or target.ndim != 2
        or min(values.shape) == 0
        or min(target.shape) == 0
        or values.shape[1] != target.shape[1]
        or not np.isfinite(values).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError(
            "samples and reference must be finite nonempty 2-D arrays of equal width"
        )
    if (
        isinstance(n_projections, bool)
        or not isinstance(n_projections, int)
        or n_projections < 1
    ):
        raise ValueError("n_projections must be a positive integer")
    directions = np.random.default_rng(seed).normal(
        size=(values.shape[1], n_projections)
    )
    directions /= np.linalg.norm(directions, axis=0)
    with np.errstate(over="raise", invalid="raise"):
        left = np.sort(values @ directions, axis=0)
        right = np.sort(target @ directions, axis=0)
        weights = None
        if len(left) == len(right):
            delta = left - right
        else:
            edges = np.unique(
                np.r_[
                    np.arange(len(left) + 1) / len(left),
                    np.arange(len(right) + 1) / len(right),
                ]
            )
            middle = (edges[1:] + edges[:-1]) / 2
            delta = (
                left[(middle * len(left)).astype(int)]
                - right[(middle * len(right)).astype(int)]
            )
            weights = np.diff(edges)
        # Scale before squaring so a representable W2 need not have a finite W2^2.
        magnitude = np.max(np.abs(delta))
        if magnitude == 0:
            return 0.0
        squared = (delta / magnitude) ** 2
        mean_square = np.mean(squared if weights is None else weights @ squared)
        return float(magnitude * np.sqrt(mean_square))


def energy_distance(samples: np.ndarray, reference: np.ndarray) -> float:
    """Return empirical energy distance for arrays shaped (draws, dimensions).

    Uses the square root of 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||, with
    independent draws from the two empirical distributions. Includes the
    zero diagonal terms in within-sample expectations; this is a nonnegative
    distance between empirical laws, not an unbiased population estimate.
    """
    values = np.asarray(samples, dtype=float)
    target = np.asarray(reference, dtype=float)
    if (
        values.ndim != 2
        or target.ndim != 2
        or values.shape[0] == 0
        or target.shape[0] == 0
        or values.shape[1] == 0
        or values.shape[1] != target.shape[1]
    ):
        raise ValueError(
            "samples and reference must be nonempty 2-D arrays of equal width"
        )
    if not np.isfinite(values).all() or not np.isfinite(target).all():
        raise ValueError("samples and reference must contain only finite values")

    # Bound the cross-distance workspace without changing the empirical law.
    cross_sum = sum(
        cdist(values[start : start + 256], target).sum()
        for start in range(0, values.shape[0], 256)
    )
    cross = cross_sum / (values.shape[0] * target.shape[0])
    within_values = 2.0 * pdist(values).sum() / values.shape[0] ** 2
    within_target = 2.0 * pdist(target).sum() / target.shape[0] ** 2
    return float(np.sqrt(max(0.0, 2.0 * cross - within_values - within_target)))


def maximum_mean_discrepancy(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    bandwidth: float,
) -> float:
    """Return empirical RBF MMD for finite (draws, features) arrays.

    The kernel is exp(-||x-y||^2 / (2 * bandwidth^2)), with finite positive
    bandwidth. Includes within-sample diagonal terms and returns the square
    root of the biased MMD-squared estimate, a nonnegative distance between
    empirical laws. Unequal draw counts are allowed. Scale features before
    calling when units differ; use the same bandwidth to compare methods.
    Pairwise kernel workspaces are bounded to 256 by 256 entries.
    """
    if np.iscomplexobj(samples) or np.iscomplexobj(reference):
        raise ValueError("samples and reference must be real-valued")
    values = np.asarray(samples, dtype=float)
    target = np.asarray(reference, dtype=float)
    if (
        values.ndim != 2
        or target.ndim != 2
        or min(values.shape) == 0
        or min(target.shape) == 0
        or values.shape[1] != target.shape[1]
        or not np.isfinite(values).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError(
            "samples and reference must be finite nonempty 2-D arrays of equal width"
        )
    if (
        isinstance(bandwidth, (bool, np.bool_))
        or not isinstance(bandwidth, (int, float, np.integer, np.floating))
        or not np.isfinite(bandwidth)
        or bandwidth <= 0
    ):
        raise ValueError("bandwidth must be finite and positive")

    # Divide coordinates first to avoid overflowing/underflowing bandwidth^2.
    with np.errstate(over="raise", invalid="raise"):
        values = values / bandwidth
        target = target / bandwidth
    within_values = _rbf_kernel_mean(values, values)
    within_target = _rbf_kernel_mean(target, target)
    cross = _rbf_kernel_mean(values, target)
    return float(np.sqrt(max(0.0, within_values + within_target - 2.0 * cross)))


def _rbf_kernel_mean(left: np.ndarray, right: np.ndarray) -> float:
    def block_sums() -> Iterator[float]:
        for start in range(0, len(left), 256):
            first = start if left is right else 0
            for stop in range(first, len(right), 256):
                squared = cdist(
                    left[start : start + 256],
                    right[stop : stop + 256],
                    metric="sqeuclidean",
                )
                # Infinite squared distances have a well-defined zero kernel.
                squared *= -0.5
                np.exp(squared, out=squared)
                weight = 2 if left is right and stop != start else 1
                yield weight * float(squared.sum())

    return math.fsum(block_sums()) / (len(left) * len(right))

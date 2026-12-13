"""Paired inference over independent simulation paths."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def bootstrap_path_means(
    values: ArrayLike, path_ids: ArrayLike, *, repetitions: int, seed: int
) -> NDArray[np.float64]:
    """Resample whole paths jointly for all columns of an (observations, scores) array.

    The returned (repetitions, scores) means weight every origin on a drawn
    path equally, including when paths have different numbers of origins.
    """
    scores = np.asarray(values, dtype=float)
    paths = np.asarray(path_ids)
    if (
        scores.ndim != 2
        or scores.shape[1] == 0
        or paths.shape != (len(scores),)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("expected finite score columns and a path ID per observation")
    _, codes, counts = np.unique(paths, return_inverse=True, return_counts=True)
    n_paths = len(counts)
    if n_paths < 2 or repetitions < 2:
        raise ValueError("bootstrap requires at least two paths and two resamples")

    sums = np.stack([np.bincount(codes, weights=column) for column in scores.T])
    means = np.empty((repetitions, len(sums)))
    rng = np.random.default_rng(seed)
    # Limit the index array to roughly one million entries even for large runs.
    batch_size = max(1, 1_000_000 // n_paths)
    for start in range(0, repetitions, batch_size):
        stop = min(start + batch_size, repetitions)
        indices = rng.integers(n_paths, size=(stop - start, n_paths))
        sizes = counts[indices].sum(axis=1)
        for column, totals in enumerate(sums):
            means[start:stop, column] = totals[indices].sum(axis=1) / sizes
    return means


def model_confidence_set(
    losses: ArrayLike,
    path_ids: ArrayLike,
    *,
    repetitions: int,
    seed: int,
    alpha: float = 0.05,
) -> NDArray[np.bool_]:
    """Return membership by model using Hansen, Lunde and Nason's range test.

    Each row of the (observations, models) loss matrix is a matched origin.
    Resample independent path IDs jointly and test at level alpha at each step.
    """
    values = np.asarray(losses, dtype=float)
    if (
        values.ndim != 2
        or values.shape[0] < 2
        or values.shape[1] < 2
        or not np.isfinite(values).all()
        or not 0 < alpha < 1
    ):
        raise ValueError(
            "expected finite losses for multiple models and paths and 0 < alpha < 1"
        )

    # One orientation per pair suffices for T_R. The sign identifies the loser.
    left, right = np.triu_indices(values.shape[1], k=1)
    differences = values[:, left] - values[:, right]
    # Opposite coverage or log errors can have equal squares up to roundoff.
    # A spurious constant gap would otherwise force rejection at every size.
    differences[np.isclose(values[:, left], values[:, right], rtol=1e-12, atol=0)] = 0
    # Pairwise t-statistics are scale invariant. Bound the centered draws
    # before squaring them to estimate the standard errors.
    scale = np.max(np.abs(differences), axis=0)
    differences /= np.where(scale > 0, scale, 1.0)
    means = differences.mean(axis=0)
    # Impose equal expected loss in the bootstrap. Pairwise statistics stay
    # fixed as models leave the set, so every step can reuse these same draws.
    draws = bootstrap_path_means(
        differences - means, path_ids, repetitions=repetitions, seed=seed
    )
    errors = np.sqrt(np.mean(np.square(draws), axis=0))
    # A constant nonzero gap always favors the lower-loss model. Identical
    # losses contribute zero to both the observed and resampled statistics.
    constant = errors == 0
    errors[constant] = 1.0
    observed = means / errors
    separated = constant & (means != 0)
    observed[separated] = np.copysign(np.inf, means[separated])
    np.abs(draws, out=draws)
    draws /= errors

    retained = np.ones(values.shape[1], dtype=bool)
    while retained.sum() > 1:
        pairs = np.flatnonzero(retained[left] & retained[right])
        worst = pairs[np.argmax(np.abs(observed[pairs]))]
        statistic = observed[worst]
        null_range = draws[:, pairs].max(axis=1)
        exceedances = np.count_nonzero(null_range >= abs(statistic))
        if (exceedances + 1) / (repetitions + 1) >= alpha:
            break
        retained[left[worst] if statistic > 0 else right[worst]] = False
    return retained

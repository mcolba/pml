"""Historical IV-factor and observable spot-return scenario generators."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.garch import GARCH11


@dataclass(frozen=True)
class HistoricalScenarioPool:
    """Deterministic historical scenarios and their filtering metadata.

    Attributes:
        shocks: Reconstructed shocks shaped ``(dates, assets, IV_nodes+1)``.
        score_residuals: Retained joint PCA-factor/spot score residuals shaped
            ``(dates, factors+assets)``. For unfiltered HS these are the raw
            projected scores.
        terminal_variance: Terminal score variance shaped ``(factors+assets,)``.
        scenario_ids: Unique integer identifiers shaped ``(dates,)`` and aligned
            row-for-row with ``shocks``.
    """

    shocks: NDArray[np.float64]
    score_residuals: NDArray[np.float64]
    terminal_variance: NDArray[np.float64]
    scenario_ids: NDArray[np.int64]

    def __post_init__(self) -> None:
        rows = len(self.shocks) if self.shocks.ndim == 3 else -1
        if (
            rows < 1
            or self.score_residuals.ndim != 2
            or self.score_residuals.shape[0] != rows
            or self.terminal_variance.shape != (self.score_residuals.shape[1],)
            or self.scenario_ids.shape != (rows,)
            or self.scenario_ids.dtype.kind not in "iu"
            or len(np.unique(self.scenario_ids)) != rows
            or not np.isfinite(self.shocks).all()
            or not np.isfinite(self.score_residuals).all()
            or not np.isfinite(self.terminal_variance).all()
            or np.any(self.terminal_variance <= 0)
        ):
            raise ValueError(
                "historical scenario arrays must be finite, aligned and have "
                "unique integer scenario IDs and positive terminal variances"
            )


def quantile_map_marginals(
    source: ArrayLike, target: ArrayLike
) -> NDArray[np.float64]:
    """Apply equal-weight one-dimensional empirical OT to every marginal.

    Args:
        source: Source scenarios shaped ``(samples, assets)``.
        target: Target scenarios with the same shape as ``source``.

    Returns:
        Source rows with each column replaced by the sorted target marginal.
        Stable source ranks preserve the source empirical rank copula when
        marginal values are distinct; ties are resolved in their input order.

    Notes:
        This is the empirical monotone rearrangement in one dimension; see
        Peyré and Cuturi, *Computational Optimal Transport*, Section 2.6
        (https://arxiv.org/abs/1803.00567).
    """
    source_values = np.asarray(source, dtype=float)
    target_values = np.asarray(target, dtype=float)
    if (
        source_values.ndim != 2
        or source_values.shape != target_values.shape
        or 0 in source_values.shape
        or not np.isfinite(source_values).all()
        or not np.isfinite(target_values).all()
    ):
        raise ValueError(
            "source and target must be finite, nonempty (samples, assets) "
            "arrays with identical shapes"
        )

    mapped = np.empty_like(source_values)
    for asset in range(source_values.shape[1]):
        source_order = np.argsort(source_values[:, asset], kind="stable")
        mapped[source_order, asset] = np.sort(
            target_values[:, asset], kind="stable"
        )
    return mapped


@dataclass(frozen=True)
class _SurfacePCA:
    """A training-only correlation PCA on a common IV grid."""

    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    axes: NDArray[np.float64]

    @classmethod
    def fit(cls, changes: NDArray[np.float64], count: int) -> "_SurfacePCA":
        # Stack name/date observations vertically, keeping one column per node.
        rows = changes.reshape(-1, changes.shape[-1])
        mean, scale = rows.mean(axis=0), rows.std(axis=0)
        scale[scale == 0] = 1.0
        axes = np.linalg.svd((rows - mean) / scale, full_matrices=False)[2][:count]
        return cls(mean, scale, axes)

    def scores(self, changes: NDArray[np.float64]) -> NDArray[np.float64]:
        return ((changes - self.mean) / self.scale) @ self.axes.T

    def reconstruct(self, scores: NDArray[np.float64]) -> NDArray[np.float64]:
        return (scores @ self.axes) * self.scale + self.mean


@dataclass(frozen=True)
class FilteredSurfaceHistory:
    """Date-aligned FHS outputs before choosing a donor for the masked surface.

    For D history dates, A assets including the masked stock, P nodes and K
    components per surface, IV arrays cover only the A-1 observable surfaces.
    Spot returns and terminal variances are in original log-return units.
    """

    iv: NDArray[np.float64]  # (D, A-1, P)
    spots: NDArray[np.float64]  # (D, A)
    iv_residuals: NDArray[np.float64]  # (D, (A-1)*K), index then each liquid name
    terminal_spot_variance: NDArray[np.float64]  # (A,)


def filtered_surface_history(
    training: ArrayLike,
    history: ArrayLike,
    n_components: int,
    *,
    decay: float | None = None,
    garch: bool = False,
) -> FilteredSurfaceHistory:
    """Fit separate index and pooled stock PCAs and filter each score series.

    Inputs have shape (dates, assets, IV nodes + 1), with log spot returns
    last. Assets are the index, liquid stocks, then one stock with masked IV
    and observed spot. Only training data determine both bases and scales.
    Specify either an EWMA decay or GARCH. Each history date is retained once.
    """
    train = np.asarray(training, dtype=float)
    test = np.asarray(history, dtype=float)
    if (
        train.ndim != 3
        or train.shape[0] < 2
        or train.shape[1] < 3
        or train.shape[2] < 2
        or test.ndim != 3
        or not len(test)
        or test.shape[1:] != train.shape[1:]
    ):
        raise ValueError(
            "FHS requires aligned index, liquid stock and masked stock panels"
        )
    if (
        isinstance(n_components, bool)
        or not isinstance(n_components, int)
        or not 1 <= n_components <= min(len(train) - 1, train.shape[2] - 1)
    ):
        raise ValueError(
            "n_components must fit a single IV grid and the training dates"
        )
    for panel in (train, test):
        if (
            not np.isfinite(panel[:, :-1, :-1]).all()
            or not np.isfinite(panel[..., -1]).all()
        ):
            raise ValueError(
                "FHS requires finite observable IV changes and spot returns"
            )
    if not isinstance(garch, (bool, np.bool_)) or garch == (decay is not None):
        raise ValueError("FHS requires either an EWMA decay or GARCH")

    index = _SurfacePCA.fit(train[:, 0, :-1], n_components)
    names = _SurfacePCA.fit(train[:, 1:-1, :-1], n_components)
    spot_mean = train[..., -1].mean(axis=0)
    spot_scale = train[..., -1].std(axis=0)
    spot_scale[spot_scale == 0] = 1.0

    def scores(panel: NDArray[np.float64]) -> NDArray[np.float64]:
        # Keep names in separate columns so a filter never crosses name histories.
        stock_scores = names.scores(panel[:, 1:-1, :-1])
        return np.column_stack(
            (
                index.scores(panel[:, 0, :-1]),
                stock_scores.reshape(len(panel), -1),
                (panel[..., -1] - spot_mean) / spot_scale,
            )
        )

    calibration, observed = scores(train), scores(test)
    volatility = (
        GARCH11.fit(calibration) if decay is None else GARCH11.ewma(decay, calibration)
    )
    initial = volatility.filter(calibration)[-1]
    variances = volatility.filter(observed, initial)
    residuals = (observed - volatility.mean) / np.sqrt(variances[:-1])
    terminal = volatility.mean + residuals * np.sqrt(variances[-1])

    n_assets = train.shape[1]
    iv = np.empty_like(test[:, :-1, :-1])
    iv[:, 0] = index.reconstruct(terminal[:, :n_components])
    iv[:, 1:] = names.reconstruct(
        terminal[:, n_components:-n_assets].reshape(
            len(test), n_assets - 2, n_components
        )
    )
    spots = terminal[:, -n_assets:] * spot_scale + spot_mean
    if not np.isfinite(iv).all() or not np.isfinite(spots).all():
        raise FloatingPointError("FHS reconstruction produced non-finite scenarios")
    return FilteredSurfaceHistory(
        iv=iv,
        spots=spots,
        iv_residuals=residuals[:, :-n_assets],
        terminal_spot_variance=variances[-1, -n_assets:] * spot_scale**2,
    )


class FilteredHistoricalSpotSimulation:
    """Legacy standalone spot-FHS sampler for external callers.

    ``fit`` uses the calibration sample only for centering, scaling, and the
    initial EWMA state. Every subsequent history row is standardized by the
    *prior* EWMA variance before that row updates the state. Those history
    residuals, rather than the calibration residuals, form the scenario pool.
    Sampling complete rows preserves contemporaneous cross-asset dependence.

    The scenario experiments use :func:`filtered_surface_history` to retain
    every joint testing row exactly once.
    """

    def __init__(self, decay: float = 0.94) -> None:
        if not np.isfinite(decay) or not 0 < decay < 1:
            raise ValueError("decay must lie strictly between zero and one")
        self.decay = float(decay)

    @staticmethod
    def _returns(
        values: ArrayLike, *, name: str, min_rows: int
    ) -> NDArray[np.float64]:
        returns = np.asarray(values, dtype=float)
        if (
            returns.ndim != 2
            or returns.shape[0] < min_rows
            or returns.shape[1] == 0
            or not np.isfinite(returns).all()
        ):
            raise ValueError(
                f"{name} must contain finite (dates, assets) spot returns"
            )
        return returns

    def fit(
        self, calibration: ArrayLike, history: ArrayLike
    ) -> "FilteredHistoricalSpotSimulation":
        """Fit from earlier calibration returns and the observable pool history.

        Args:
            calibration: Earlier returns shaped ``(calibration_dates, assets)``.
            history: Later observable returns shaped ``(pool_dates, assets)``.

        The fitted scenario pool has exactly ``len(history)`` rows. Calls to
        :meth:`sample` do not mutate the terminal EWMA forecast state.
        """
        fitted = self._returns(calibration, name="calibration", min_rows=2)
        observed = self._returns(history, name="history", min_rows=1)
        if observed.shape[1] != fitted.shape[1]:
            raise ValueError("history assets must match calibration assets")

        self.event_shape_ = (fitted.shape[1],)
        self.mean_ = fitted.mean(axis=0)
        self.scale_ = fitted.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        calibration_scores = (fitted - self.mean_) / self.scale_
        variance = np.maximum(calibration_scores.var(axis=0), 1e-12)

        # Bring the filter causally to the end of the calibration period.
        for score in calibration_scores:
            variance = np.maximum(
                self.decay * variance + (1 - self.decay) * score**2, 1e-12
            )

        history_scores = (observed - self.mean_) / self.scale_
        residuals = np.empty_like(history_scores)
        for row, score in enumerate(history_scores):
            residuals[row] = score / np.sqrt(variance)
            variance = np.maximum(
                self.decay * variance + (1 - self.decay) * score**2, 1e-12
            )

        self.residuals_ = residuals
        self.variance_ = variance
        return self

    @property
    def available_scenarios(self) -> int:
        """Return the number of observable-history residual rows."""
        if not hasattr(self, "residuals_"):
            raise RuntimeError("fit must precede available_scenarios")
        return len(self.residuals_)

    def sample(
        self,
        n_samples: int,
        *,
        seed: int | None = None,
        replace: bool = True,
    ) -> NDArray[np.float64]:
        """Draw terminally rescaled spot returns shaped ``(samples, assets)``."""
        if not hasattr(self, "residuals_"):
            raise RuntimeError("fit must precede sample")
        if (
            isinstance(n_samples, bool)
            or not isinstance(n_samples, (int, np.integer))
            or n_samples < 1
        ):
            raise ValueError("n_samples must be a positive integer")
        if not isinstance(replace, (bool, np.bool_)):
            raise ValueError("replace must be boolean")
        if not replace and n_samples > self.available_scenarios:
            raise ValueError(
                "n_samples cannot exceed available scenarios without replacement"
            )

        generator = np.random.default_rng(seed)
        rows = (
            generator.integers(self.available_scenarios, size=n_samples)
            if replace
            else generator.choice(
                self.available_scenarios, size=n_samples, replace=False
            )
        )
        scores = self.residuals_[rows] * np.sqrt(self.variance_)
        return scores * self.scale_ + self.mean_


class PCAHistoricalSimulation:
    """Legacy joint IV-factor and spot sampler, optionally volatility-filtered.

    PCA acts on train-standardized index/name IV changes only; spot returns
    remain explicit. Complete rows preserve IV/spot and cross-name dependence.
    FHS filters both IV scores and spot shocks by their prior variance from an
    EWMA (``decay``) or a column-wise GARCH(1,1) calibrated by Gaussian QMLE on
    the fitted scores (``garch=True``). :meth:`scenario_pool` is the
    deterministic experiment interface; the legacy :meth:`sample` method remains
    available for callers that explicitly resample.
    """

    def __init__(
        self,
        n_components: int = 4,
        decay: float | None = None,
        *,
        garch: bool = False,
    ) -> None:
        if (
            isinstance(n_components, bool)
            or not isinstance(n_components, int)
            or n_components < 1
        ):
            raise ValueError("n_components must be a positive integer")
        if decay is not None and (not np.isfinite(decay) or not 0 < decay < 1):
            raise ValueError("decay must lie strictly between zero and one")
        if not isinstance(garch, (bool, np.bool_)):
            raise ValueError("garch must be boolean")
        if garch and decay is not None:
            raise ValueError("FHS uses either an EWMA decay or GARCH, not both")
        self.n_components = n_components
        self.decay = decay
        self.garch = bool(garch)

    @property
    def filtered(self) -> bool:
        """Return whether scores are volatility-filtered (FHS) rather than HS."""
        return self.garch or self.decay is not None

    def fit(self, observations: ArrayLike) -> "PCAHistoricalSimulation":
        """Fit on ``(dates, assets, IV_nodes+1)`` training shocks; spot is last."""
        x = np.asarray(observations, dtype=float)
        if (
            x.ndim != 3
            or x.shape[0] < 2
            or x.shape[-1] < 2
            or not np.isfinite(x).all()
            or 0 in x.shape
        ):
            raise ValueError(
                "observations require finite (dates, assets, IV_nodes+1) shocks"
            )
        self.event_shape_ = x.shape[1:]
        iv_size = x.shape[1] * (x.shape[2] - 1)
        if self.n_components > min(x.shape[0] - 1, iv_size):
            raise ValueError("n_components exceeds the available PCA dimensions")
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        normalized_iv = ((x - self.mean_) / self.scale_)[..., :-1].reshape(
            len(x), iv_size
        )
        self.components_ = np.linalg.svd(normalized_iv, full_matrices=False)[2][
            : self.n_components
        ]
        self.scores_ = self._scores(x)
        self.variance_ = np.maximum(self.scores_.var(axis=0), 1e-12)
        self.residuals_ = self.scores_.copy()
        self.volatility_filter_: GARCH11 | None = None
        if self.filtered:
            self.volatility_filter_ = (
                GARCH11.fit(self.scores_)
                if self.decay is None
                else GARCH11.ewma(self.decay, self.scores_)
            )
            variances = self.volatility_filter_.filter(self.scores_)
            self.residuals_ = (
                self.scores_ - self.volatility_filter_.mean
            ) / np.sqrt(variances[:-1])
            self.variance_ = variances[-1]
        return self

    def _scores(self, observations: NDArray[np.float64]) -> NDArray[np.float64]:
        normalized = (observations - self.mean_) / self.scale_
        iv = normalized[..., :-1].reshape(len(observations), self.components_.shape[1])
        return np.column_stack((iv @ self.components_.T, normalized[..., -1]))

    def _observations(
        self, values: ArrayLike, *, name: str, allow_empty: bool = False
    ) -> NDArray[np.float64]:
        observations = np.asarray(values, dtype=float)
        if (
            observations.ndim != len(self.event_shape_) + 1
            or observations.shape[1:] != self.event_shape_
            or (not allow_empty and len(observations) == 0)
            or not np.isfinite(observations).all()
        ):
            qualifier = "possibly empty " if allow_empty else "nonempty "
            raise ValueError(
                f"{name} must contain finite {qualifier}observations matching "
                "the fitted event shape"
            )
        return observations

    def _inverse_scores(self, scores: NDArray[np.float64]) -> NDArray[np.float64]:
        normalized = np.empty((len(scores),) + self.event_shape_)
        normalized[..., :-1] = (
            scores[:, : self.n_components] @ self.components_
        ).reshape(len(scores), self.event_shape_[0], self.event_shape_[1] - 1)
        normalized[..., -1] = scores[:, self.n_components :]
        return normalized * self.scale_ + self.mean_

    def scenario_pool(
        self,
        validation: ArrayLike,
        history: ArrayLike,
        *,
        scenario_ids: ArrayLike | None = None,
    ) -> HistoricalScenarioPool:
        """Return every testing-history scenario once in chronological order.

        PCA loadings, normalization, filter parameters and the initial
        variance state are fixed by :meth:`fit`. For FHS, ``validation``
        advances the variance without entering the pool. Each ``history`` score
        is standardized by the variance available before that row updates the
        filter, and every retained residual is rescaled at the terminal
        variance. For unfiltered HS, validation has no effect and every
        projected history row is returned.

        Args:
            validation: Warm-up shocks shaped ``(dates, assets, IV_nodes+1)``;
                it may be empty.
            history: Pool shocks with the same trailing shape and at least one row.
            scenario_ids: Optional unique integer row identifiers. By default,
                chronological identifiers ``0, ..., len(history)-1`` are used.

        Returns:
            Deterministic reconstructed shocks and aligned filtering metadata.
        """
        if not hasattr(self, "scores_"):
            raise RuntimeError("fit must precede scenario_pool")
        warmup = self._observations(validation, name="validation", allow_empty=True)
        observed = self._observations(history, name="history")
        if scenario_ids is None:
            ids = np.arange(len(observed), dtype=np.int64)
        else:
            ids = np.asarray(scenario_ids)
            if (
                ids.shape != (len(observed),)
                or ids.dtype.kind not in "iu"
                or len(np.unique(ids)) != len(ids)
            ):
                raise ValueError(
                    "scenario_ids must contain one unique integer per history row"
                )
            ids = ids.astype(np.int64, copy=True)

        variance = self.variance_.copy()
        history_scores = self._scores(observed)
        if self.volatility_filter_ is None:
            residuals = history_scores.copy()
            terminal_scores = history_scores
        else:
            volatility = self.volatility_filter_
            for score in self._scores(warmup):
                variance = volatility.update(variance, score)
            variances = volatility.filter(history_scores, variance)
            residuals = (history_scores - volatility.mean) / np.sqrt(variances[:-1])
            variance = variances[-1]
            terminal_scores = volatility.mean + residuals * np.sqrt(variance)

        return HistoricalScenarioPool(
            shocks=self._inverse_scores(terminal_scores),
            score_residuals=residuals,
            terminal_variance=variance,
            scenario_ids=ids,
        )

    @property
    def available_scenarios(self) -> int:
        """Return the number of fitted historical innovation rows."""
        if not hasattr(self, "scores_"):
            raise RuntimeError("fit must precede available_scenarios")
        return len(self.scores_)

    def sample(
        self,
        n_samples: int,
        *,
        seed: int | None = None,
        history: ArrayLike | None = None,
        replace: bool = True,
    ) -> NDArray[np.float64]:
        """Draw ``(samples, assets, IV_nodes+1)`` historical scenarios.

        History updates the FHS forecast variance without refitting PCA or adding
        innovations to the resampling pool. With ``replace=False``, each fitted
        innovation is selected at most once. Calls do not mutate fitted state.
        """
        if not hasattr(self, "scores_"):
            raise RuntimeError("fit must precede sample")
        if (
            isinstance(n_samples, bool)
            or not isinstance(n_samples, (int, np.integer))
            or n_samples < 1
        ):
            raise ValueError("n_samples must be a positive integer")
        if not isinstance(replace, (bool, np.bool_)):
            raise ValueError("replace must be boolean")
        if not replace and n_samples > self.available_scenarios:
            raise ValueError(
                "n_samples cannot exceed available scenarios without replacement"
            )
        variance = self.variance_.copy()
        if history is not None:
            past = np.asarray(history, dtype=float)
            if (
                past.ndim != len(self.event_shape_) + 1
                or past.shape[1:] != self.event_shape_
                or not np.isfinite(past).all()
            ):
                raise ValueError("history must match fitted observation features")
            if self.volatility_filter_ is not None:
                for score in self._scores(past):
                    variance = self.volatility_filter_.update(variance, score)
        generator = np.random.default_rng(seed)
        rows = (
            generator.integers(self.available_scenarios, size=n_samples)
            if replace
            else generator.choice(
                self.available_scenarios, size=n_samples, replace=False
            )
        )
        scores = self.residuals_[rows]
        if self.volatility_filter_ is not None:
            scores = self.volatility_filter_.mean + scores * np.sqrt(variance)
        return self._inverse_scores(scores)

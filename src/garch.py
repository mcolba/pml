"""Column-wise Gaussian GARCH(1,1) volatility filters and QMLE calibration."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.signal import lfilter

VARIANCE_FLOOR = 1e-12
_MAX_PERSISTENCE = 1.0 - 1e-6
_MIN_QMLE_ROWS = 10


def _columns(values: ArrayLike, *, name: str, min_rows: int) -> NDArray[np.float64]:
    data = np.asarray(values, dtype=float)
    if (
        data.ndim != 2
        or data.shape[0] < min_rows
        or data.shape[1] == 0
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            f"{name} must be a finite (dates, columns) array with at least "
            f"{min_rows} rows"
        )
    return data


def _qmle_variances(
    parameters: NDArray[np.float64], squared: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Prior variances of unit-variance innovations, started at their sample variance."""
    omega, persistence, share = parameters
    alpha, beta = persistence * share, persistence * (1.0 - share)
    variance = np.empty_like(squared)
    variance[0] = 1.0
    variance[1:] = lfilter(
        [1.0], [1.0, -beta], omega + alpha * squared[:-1], zi=[beta]
    )[0]
    return variance


def _negative_quasi_log_likelihood(
    parameters: NDArray[np.float64], squared: NDArray[np.float64]
) -> float:
    variance = _qmle_variances(parameters, squared)
    return 0.5 * float(np.mean(np.log(variance) + squared / variance))


@dataclass(frozen=True)
class GARCH11:
    """Independent constant-mean GARCH(1,1) recursions, one per column.

    For column values ``x_t = mean + e_t``, the variance of ``e_t`` available
    before observing row ``t`` follows
    ``h_{t+1} = omega + alpha * e_t**2 + beta * h_t`` with ``h_0 =
    initial_variance``. EWMA is the integrated special case ``omega = 0``,
    ``alpha = 1 - decay`` and ``beta = decay``. Every variance is floored at
    :data:`VARIANCE_FLOOR`.

    Attributes:
        mean: Column locations shaped ``(columns,)``.
        omega: Nonnegative variance intercepts shaped ``(columns,)``.
        alpha: Nonnegative squared-innovation loadings shaped ``(columns,)``.
        beta: Nonnegative variance persistence loadings shaped ``(columns,)``.
        initial_variance: Positive starting variances shaped ``(columns,)``.
    """

    mean: NDArray[np.float64]
    omega: NDArray[np.float64]
    alpha: NDArray[np.float64]
    beta: NDArray[np.float64]
    initial_variance: NDArray[np.float64]

    def __post_init__(self) -> None:
        fields = {
            name: np.array(getattr(self, name), dtype=float, copy=True)
            for name in ("mean", "omega", "alpha", "beta", "initial_variance")
        }
        shape = fields["mean"].shape
        if (
            len(shape) != 1
            or shape[0] == 0
            or any(value.shape != shape for value in fields.values())
            or not all(np.isfinite(value).all() for value in fields.values())
            or any(
                np.any(fields[name] < 0) for name in ("omega", "alpha", "beta")
            )
            or np.any(fields["initial_variance"] <= 0)
        ):
            raise ValueError(
                "GARCH parameters must be finite, aligned one-dimensional arrays "
                "with nonnegative loadings and positive initial variances"
            )
        for name, value in fields.items():
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def columns(self) -> int:
        """Return the number of independently filtered columns."""
        return len(self.mean)

    @classmethod
    def ewma(cls, decay: float, values: ArrayLike) -> GARCH11:
        """Return a zero-mean EWMA filter started at the sample variance.

        Args:
            decay: EWMA decay strictly between zero and one.
            values: Calibration rows shaped ``(dates, columns)``; only their
                population variances are used.
        """
        if (
            isinstance(decay, bool)
            or not isinstance(decay, (int, float, np.floating))
            or not np.isfinite(decay)
            or not 0 < decay < 1
        ):
            raise ValueError("decay must lie strictly between zero and one")
        data = _columns(values, name="EWMA calibration values", min_rows=1)
        columns = data.shape[1]
        return cls(
            mean=np.zeros(columns),
            omega=np.zeros(columns),
            alpha=np.full(columns, 1.0 - float(decay)),
            beta=np.full(columns, float(decay)),
            initial_variance=np.maximum(data.var(axis=0), VARIANCE_FLOOR),
        )

    @classmethod
    def fit(cls, values: ArrayLike) -> GARCH11:
        """Calibrate each column by Gaussian quasi-maximum likelihood.

        The location is the sample mean. Each demeaned column is divided by its
        population standard deviation before optimization, so ``alpha`` and
        ``beta`` are scale invariant and ``omega`` is returned in the original
        squared units. The recursion starts at the sample variance and enforces
        ``omega > 0`` and ``alpha + beta < 1``.

        Args:
            values: Calibration rows shaped ``(dates, columns)``.

        Returns:
            Fitted filter whose initial variances are the sample variances.
        """
        data = _columns(values, name="GARCH calibration values", min_rows=_MIN_QMLE_ROWS)
        mean = data.mean(axis=0)
        variance = data.var(axis=0)
        if np.any(variance <= VARIANCE_FLOOR):
            raise ValueError("GARCH calibration requires nondegenerate columns")
        standardized = (data - mean) / np.sqrt(variance)
        start = np.array([0.05, 0.95, 0.05 / 0.95])
        bounds = [(1e-8, 10.0), (0.0, _MAX_PERSISTENCE), (0.0, 1.0)]
        omega = np.empty(data.shape[1])
        alpha = np.empty_like(omega)
        beta = np.empty_like(omega)
        for column in range(data.shape[1]):
            squared = standardized[:, column] ** 2
            result = minimize(
                _negative_quasi_log_likelihood,
                start,
                args=(squared,),
                method="L-BFGS-B",
                bounds=bounds,
            )
            if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
                raise RuntimeError(f"GARCH QMLE failed for column {column}")
            if not result.success:
                warnings.warn(
                    f"GARCH QMLE did not report convergence for column {column}: "
                    f"{result.message}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            unit_omega, persistence, share = result.x
            omega[column] = unit_omega * variance[column]
            alpha[column] = persistence * share
            beta[column] = persistence * (1.0 - share)
        return cls(mean, omega, alpha, beta, variance)

    def _check_values(self, values: ArrayLike, *, allow_empty: bool) -> NDArray[np.float64]:
        data = _columns(values, name="filtered values", min_rows=0 if allow_empty else 1)
        if data.shape[1] != self.columns:
            raise ValueError("filtered values must have one column per GARCH recursion")
        return data

    def update(
        self, variance: ArrayLike, values: ArrayLike
    ) -> NDArray[np.float64]:
        """Advance prior variances ``(columns,)`` by one observed row ``(columns,)``."""
        innovation = np.asarray(values, dtype=float) - self.mean
        return np.maximum(
            self.omega + self.beta * np.asarray(variance, dtype=float)
            + self.alpha * innovation**2,
            VARIANCE_FLOOR,
        )

    def filter(
        self, values: ArrayLike, variance: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Return prior variances for every row and the terminal forecast.

        Args:
            values: Observed rows shaped ``(dates, columns)``; may be empty.
            variance: Starting prior variances shaped ``(columns,)``. Defaults
                to :attr:`initial_variance`.

        Returns:
            Array shaped ``(dates + 1, columns)``. Row ``t`` is the variance
            available before observing ``values[t]``; the final row is the
            one-step forecast after the last observation.
        """
        data = self._check_values(values, allow_empty=True)
        current = (
            self.initial_variance.copy()
            if variance is None
            else np.asarray(variance, dtype=float)
        )
        if (
            current.shape != (self.columns,)
            or not np.isfinite(current).all()
            or np.any(current <= 0)
        ):
            raise ValueError("starting variances must be finite, positive and aligned")
        variances = np.empty((len(data) + 1, self.columns))
        variances[0] = np.maximum(current, VARIANCE_FLOOR)
        for row, observed in enumerate(data):
            variances[row + 1] = self.update(variances[row], observed)
        return variances

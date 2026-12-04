"""Cohen--Reisinger--Wang static-arbitrage detection on native option nodes.

The authors' ``arbitragerepair`` implementation constructs all six constraint
families from their paper, https://arxiv.org/abs/2008.09454. No option prices are
interpolated, filtered or repaired here.
"""

import warnings
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix

from src.risk.portfolio import black_scholes

CONSTRAINT_FAMILIES = (
    "outright",
    "vertical_spread",
    "vertical_butterfly",
    "calendar_spread",
    "calendar_vertical_spread",
    "calendar_butterfly",
)


@dataclass(frozen=True)
class CohenArbitrageDiagnostics:
    """Per-sample native-grid counts and normalized constraint residual penalties.

    ``counts`` and ``penalties`` map the six constraint families to arrays with
    the input's leading sample shape; ``checks`` gives constraints per sample.
    Each inequality ``A[row] @ c >= b[row]`` is divided by
    ``sum(abs(A[row])) + abs(b[row])`` before applying ``tolerance``. Penalties
    sum the positive parts of these normalized violations without thresholding.
    They are numerical residual summaries, not VolGAN's arbitrage penalty.
    """

    counts: dict[str, NDArray[np.int64]]
    checks: dict[str, int]
    penalties: dict[str, NDArray[np.float64]]
    normalized_strikes: NDArray[np.float64]
    tolerance: float
    detector_version: str
    detector: str = "cohen_reisinger_wang"
    interpolation: str = "none"
    residual_normalization: str = "unit_l1_including_constant"

    @property
    def total_count(self) -> NDArray[np.int64]:
        """Return the number of violated inequalities per sample."""
        return np.asarray(sum(self.counts.values()), dtype=np.int64)

    @property
    def total_penalty(self) -> NDArray[np.float64]:
        """Return summed unthresholded normalized violations per sample."""
        return np.asarray(sum(self.penalties.values()), dtype=float)

    @property
    def total_checks(self) -> int:
        """Return the number of inequalities evaluated per sample."""
        return sum(self.checks.values())


@dataclass(frozen=True)
class _ConstraintSystem:
    matrix: csr_matrix
    bound: NDArray[np.float64]
    checks: tuple[int, ...]
    detector_version: str


@lru_cache(maxsize=16)
def _constraint_system(
    expiries: tuple[float, ...], strikes: tuple[float, ...]
) -> _ConstraintSystem:
    """Compile the official detector once per sorted native grid, then keep CSR."""
    from arbitragerepair import constraints

    # Upstream 1.1.0 uses deprecated pandas inplace fills and casts the synthetic
    # zero-strike rows' missing raw indices. Neither changes the resulting grid.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=FutureWarning, module=r"arbitragerepair\.constraints"
        )
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in cast",
            category=RuntimeWarning,
            module=r"arbitragerepair\.constraints",
        )
        matrix, bound, checks, _ = constraints.detect(
            np.asarray(expiries), np.asarray(strikes), np.zeros(len(strikes))
        )
    if not np.isfinite(matrix).all() or not np.isfinite(bound).all():
        raise FloatingPointError("native option grid produced nonfinite constraints")
    # Near-coincident cross-expiry strikes can produce secant coefficients of
    # order 1/ulp. Positive row scaling preserves the inequalities and avoids
    # treating cancellation in huge coefficients as an economic violation.
    scale = np.abs(matrix).sum(axis=1) + np.abs(bound)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise FloatingPointError(
            "native option grid produced invalid constraint scales"
        )
    matrix /= scale[:, None]
    bound /= scale
    return _ConstraintSystem(
        csr_matrix(matrix),
        bound,
        tuple(int(count) for count in checks),
        version("arbitragerepair"),
    )


def cohen_arbitrage_diagnostics(
    calls: ArrayLike,
    expiries: ArrayLike,
    normalized_strikes: ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> CohenArbitrageDiagnostics:
    """Detect all six CRW constraint families for normalized calls ``(..., N)``.

    ``expiries`` and ``normalized_strikes`` are length-N vectors of positive
    maturities and ``K/F(T)``. ``calls`` contains ``C/(D(T)*F(T))``. Quotes may
    have different strike sets at each maturity; no interpolation is performed.
    Each expiry must have at least two distinct strikes: this excludes an
    upstream 1.1.0 single-quote boundary case whose constraint bound depends on
    the input prices. Zero option prices are retained. Arrays may be unsorted;
    sorting is applied consistently to coordinates and every call sample.
    """
    if any(np.iscomplexobj(array) for array in (calls, expiries, normalized_strikes)):
        raise ValueError("calls, expiries and normalized_strikes must be real-valued")
    values = np.asarray(calls, dtype=float)
    times = np.asarray(expiries, dtype=float)
    strikes = np.asarray(normalized_strikes, dtype=float)
    if (
        times.ndim != 1
        or strikes.ndim != 1
        or times.size == 0
        or times.shape != strikes.shape
        or values.ndim < 1
        or values.shape[-1] != times.size
        or values.size == 0
        or not all(np.isfinite(array).all() for array in (values, times, strikes))
        or np.any(times <= 0)
        or np.any(strikes <= 0)
    ):
        raise ValueError(
            "expected finite calls (..., N), positive expiries (N,) and "
            "positive normalized_strikes (N,)"
        )
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("tolerance must be finite and nonnegative")
    order = np.lexsort((strikes, times))
    times, strikes = times[order], strikes[order]
    _, quote_counts = np.unique(times, return_counts=True)
    if np.any(quote_counts < 2):
        raise ValueError("each expiry must have at least two distinct strikes")
    if np.any((np.diff(times) == 0) & (np.diff(strikes) <= 0)):
        raise ValueError("normalized strikes must be distinct within each expiry")
    system = _constraint_system(tuple(times), tuple(strikes))
    shape = values.shape[:-1]
    samples = values.reshape(-1, values.shape[-1])[:, order]
    n_samples = samples.shape[0]
    counts = {
        family: np.empty(n_samples, dtype=np.int64) for family in CONSTRAINT_FAMILIES
    }
    penalties = {family: np.empty(n_samples) for family in CONSTRAINT_FAMILIES}
    edges = np.r_[0, np.cumsum(system.checks)]
    # Bound the dense residual workspace independently of Monte Carlo budgets.
    batch_size = max(1, 262144 // max(1, system.matrix.shape[0]))
    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        violation = system.bound[:, None] - system.matrix @ samples[start:stop].T
        if not np.isfinite(violation).all():
            raise FloatingPointError("nonfinite static-arbitrage constraint residual")
        for family, left, right in zip(
            CONSTRAINT_FAMILIES, edges[:-1], edges[1:], strict=True
        ):
            residual = violation[left:right]
            counts[family][start:stop] = np.count_nonzero(residual > tolerance, axis=0)
            penalties[family][start:stop] = np.maximum(residual, 0).sum(axis=0)
    return CohenArbitrageDiagnostics(
        counts={family: values.reshape(shape) for family, values in counts.items()},
        checks=dict(zip(CONSTRAINT_FAMILIES, system.checks, strict=True)),
        penalties={
            family: values.reshape(shape) for family, values in penalties.items()
        },
        normalized_strikes=np.asarray(normalized_strikes, dtype=float).copy(),
        tolerance=float(tolerance),
        detector_version=system.detector_version,
    )


def cohen_surface_arbitrage_diagnostics(
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    tolerance: float = 1e-10,
) -> CohenArbitrageDiagnostics:
    """Detect native-grid arbitrage in IV arrays shaped ``(..., T, K)``.

    Native nodes use ``lkft = log(K/F)/sqrt(tau)``. Their normalized strikes are
    ``exp(lkft*sqrt(tau))``. Normalized call prices follow Black with forward one
    and discount one; deterministic rates and dividends cancel in ``C/(D*F)``.
    Require positive IV, increasing positive tenors and increasing lkft with at
    least two maturities and three strike nodes. No grid nodes are interpolated.
    """
    if any(np.iscomplexobj(array) for array in (iv, tenors, lkft)):
        raise ValueError("iv, tenors and lkft must be real-valued")
    values, times, coordinates = (
        np.asarray(array, dtype=float) for array in (iv, tenors, lkft)
    )
    if (
        times.ndim != 1
        or coordinates.ndim != 1
        or times.size < 2
        or coordinates.size < 3
        or values.ndim < 2
        or values.size == 0
        or values.shape[-2:] != (times.size, coordinates.size)
        or not all(np.isfinite(array).all() for array in (values, times, coordinates))
        or np.any(values <= 0)
        or np.any(times <= 0)
        or np.any(np.diff(times) <= 0)
        or np.any(np.diff(coordinates) <= 0)
    ):
        raise ValueError(
            "expected positive finite IV (..., T, K), at least two increasing "
            "positive tenors and three increasing lkft nodes"
        )
    with np.errstate(over="raise", under="ignore", invalid="raise"):
        strikes = np.exp(np.sqrt(times[:, None]) * coordinates[None, :])
    if (
        not np.isfinite(strikes).all()
        or np.any(strikes <= 0)
        or np.any(np.diff(strikes, axis=-1) <= 0)
    ):
        raise ValueError("tenor/lkft grids must give finite distinct positive strikes")
    calls = black_scholes(1.0, strikes, times[:, None], values)[0]
    result = cohen_arbitrage_diagnostics(
        calls.reshape(values.shape[:-2] + (-1,)),
        np.repeat(times, len(coordinates)),
        strikes.ravel(),
        tolerance=tolerance,
    )
    return CohenArbitrageDiagnostics(
        counts=result.counts,
        checks=result.checks,
        penalties=result.penalties,
        normalized_strikes=strikes,
        tolerance=result.tolerance,
        detector_version=result.detector_version,
    )

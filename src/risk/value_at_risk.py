"""Scenario transformations, financed P&L, and empirical one-day VaR."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def scenario_surfaces(
    current_spots: ArrayLike,
    current_iv: ArrayLike,
    shocks: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply shocks ``(draws, assets, grid+1)``: log-IV changes then spot return."""
    spots, iv, x = (
        np.asarray(a, dtype=float) for a in (current_spots, current_iv, shocks)
    )
    if (
        spots.ndim != 1
        or spots.size == 0
        or iv.ndim != 3
        or 0 in iv.shape
        or iv.shape[0] != spots.size
        or x.ndim != 3
        or x.shape[0] == 0
        or x.shape[1:] != (spots.size, np.prod(iv.shape[1:]) + 1)
        or not all(np.isfinite(a).all() for a in (spots, iv, x))
        or np.any(spots <= 0)
        or np.any(iv <= 0)
    ):
        raise ValueError(
            "expected positive spots(A), IV(A,T,K), and finite shocks(S,A,T*K+1)"
        )
    with np.errstate(over="raise", under="ignore", invalid="raise"):
        next_spots = spots * np.exp(x[..., -1])
        next_iv = iv * np.exp(x[..., :-1].reshape((len(x),) + iv.shape))
    if (
        np.any(next_spots <= 0)
        or np.any(next_iv <= 0)
        or not np.isfinite(next_spots).all()
        or not np.isfinite(next_iv).all()
    ):
        raise FloatingPointError("scenario transformation produced invalid spots or IV")
    return next_spots, next_iv


def portfolio_pnl(
    next_values: ArrayLike,
    initial_value: float,
    *,
    dt: float = 1 / 252,
    rate: float = 0.0,
    spot_dividends: ArrayLike = 0.0,
) -> NDArray[np.float64]:
    """Return horizon value plus dividend cash minus financed initial value.

    Use the same initial mark for all scenario methods. ``spot_dividends`` is
    cash received over the horizon on fixed spot hedges, in portfolio currency.
    """
    values, dividends = np.broadcast_arrays(
        np.asarray(next_values, dtype=float), np.asarray(spot_dividends, dtype=float)
    )
    if (
        not np.isfinite(values).all()
        or not np.isfinite(dividends).all()
        or not np.isfinite(initial_value)
        or not np.isfinite(rate)
        or not np.isfinite(dt)
        or dt < 0
    ):
        raise ValueError("P&L inputs must be finite and dt nonnegative")
    return values + dividends - initial_value * np.exp(rate * dt)


def value_at_risk(
    pnl: ArrayLike,
    confidence: ArrayLike = (0.95, 0.99),
) -> NDArray[np.float64]:
    """Return linear empirical quantiles of loss ``-pnl`` (no zero flooring)."""
    values, levels = np.asarray(pnl, dtype=float), np.asarray(confidence, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("pnl must be a nonempty finite vector")
    if (
        levels.ndim > 1
        or levels.size == 0
        or not np.isfinite(levels).all()
        or np.any((levels <= 0) | (levels >= 1))
    ):
        raise ValueError("confidence levels must lie strictly between zero and one")
    return np.asarray(np.quantile(-values, levels, method="linear"))


def quantile_loss(
    reference_losses: ArrayLike,
    var: float,
    confidence: float,
) -> float:
    """Return mean pinball loss for one reference-loss sample and VaR estimate."""
    losses = np.asarray(reference_losses, dtype=float)
    estimate = np.asarray(var, dtype=float)
    level = np.asarray(confidence, dtype=float)
    if losses.ndim != 1 or losses.size == 0 or not np.isfinite(losses).all():
        raise ValueError("reference_losses must be a nonempty finite vector")
    if estimate.ndim != 0 or not np.isfinite(estimate):
        raise ValueError("var must be a finite scalar")
    if level.ndim != 0 or not np.isfinite(level) or not 0 < level < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    try:
        with np.errstate(over="raise", invalid="raise"):
            residual = losses - float(estimate)
            score = np.maximum(
                float(level) * residual, (float(level) - 1.0) * residual
            )
            result = float(np.mean(score))
    except FloatingPointError as error:
        raise FloatingPointError("quantile loss is not representable") from error
    if not np.isfinite(result):
        raise FloatingPointError("quantile loss is not representable")
    return result


def exceedance_rate(reference_losses: ArrayLike, var: float) -> float:
    """Return the fraction of reference losses strictly exceeding a VaR estimate."""
    losses = np.asarray(reference_losses, dtype=float)
    estimate = np.asarray(var, dtype=float)
    if losses.ndim != 1 or losses.size == 0 or not np.isfinite(losses).all():
        raise ValueError("reference_losses must be a nonempty finite vector")
    if estimate.ndim != 0 or not np.isfinite(estimate):
        raise ValueError("var must be a finite scalar")
    return float(np.mean(losses > float(estimate)))


def relative_excess_quantile_loss(
    estimated_quantile_losses: ArrayLike,
    oracle_quantile_losses: ArrayLike,
) -> float:
    """Return mean oracle-relative pinball loss (%) after Levi et al. (2015)."""
    estimated = _finite_vector(
        estimated_quantile_losses, "estimated_quantile_losses", nonnegative=True
    )
    oracle = _finite_vector(
        oracle_quantile_losses, "oracle_quantile_losses", positive=True
    )
    if estimated.shape != oracle.shape:
        raise ValueError("estimated and oracle quantile losses must have equal shape")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result = float(100.0 * np.mean(estimated / oracle - 1.0))
    except FloatingPointError as error:
        raise FloatingPointError(
            "relative excess quantile loss is not representable"
        ) from error
    if not np.isfinite(result):
        raise FloatingPointError(
            "relative excess quantile loss is not representable"
        )
    return result


def conditional_coverage_bias(
    exceedance_rates: ArrayLike,
    confidence: float,
) -> float:
    """Return mean conditional-law coverage error (bp); see Corradi et al. (2023)."""
    errors = _coverage_errors(exceedance_rates, confidence)
    return float(10_000.0 * np.mean(errors))


def conditional_coverage_rmse(
    exceedance_rates: ArrayLike,
    confidence: float,
) -> float:
    """Return conditional-law coverage RMSE (bp); see Corradi et al. (2023)."""
    errors = _coverage_errors(exceedance_rates, confidence)
    return float(10_000.0 * np.sqrt(np.mean(np.square(errors))))


def log_var_bias(estimated_var: ArrayLike, oracle_var: ArrayLike) -> float:
    """Return mean log VaR ratio, adapting Tofallis' (2015) accuracy ratio."""
    return float(np.mean(_log_var_errors(estimated_var, oracle_var)))


def log_var_rmse(estimated_var: ArrayLike, oracle_var: ArrayLike) -> float:
    """Return RMSE of log VaR ratios, adapting Tofallis (2015)."""
    errors = _log_var_errors(estimated_var, oracle_var)
    return float(np.sqrt(np.mean(np.square(errors))))


def _coverage_errors(
    exceedance_rates: ArrayLike,
    confidence: float,
) -> NDArray[np.float64]:
    rates = _finite_vector(exceedance_rates, "exceedance_rates", nonnegative=True)
    level = np.asarray(confidence, dtype=float)
    if np.any(rates > 1):
        raise ValueError("exceedance_rates must not exceed one")
    if level.ndim != 0 or not np.isfinite(level) or not 0 < level < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    return rates - (1.0 - float(level))


def _log_var_errors(
    estimated_var: ArrayLike,
    oracle_var: ArrayLike,
) -> NDArray[np.float64]:
    estimated = _finite_vector(estimated_var, "estimated_var", positive=True)
    oracle = _finite_vector(oracle_var, "oracle_var", positive=True)
    if estimated.shape != oracle.shape:
        raise ValueError("estimated and oracle VaR must have equal shape")
    return np.asarray(np.log(estimated) - np.log(oracle), dtype=float)


def _finite_vector(
    values: ArrayLike,
    label: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    if array.ndim > 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a nonempty finite scalar or vector")
    array = array.reshape(-1)
    if positive and np.any(array <= 0):
        raise ValueError(f"{label} must be strictly positive")
    if nonnegative and np.any(array < 0):
        raise ValueError(f"{label} must be nonnegative")
    return array

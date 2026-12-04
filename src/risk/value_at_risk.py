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

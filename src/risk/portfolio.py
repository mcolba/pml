"""European option portfolios and valuation on simulated IV surfaces."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import ndtr

FloatArray = NDArray[np.float64]


def black_scholes(
    spot: ArrayLike,
    strike: ArrayLike,
    tau: ArrayLike,
    volatility: ArrayLike,
    *,
    rate: float = 0.0,
    dividend: ArrayLike = 0.0,
    is_call: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return broadcast Black prices, spot deltas, and vegas per unit IV."""
    s, k, t, vol, q = np.broadcast_arrays(spot, strike, tau, volatility, dividend)
    if (
        not all(np.isfinite(a).all() for a in (s, k, t, vol, q))
        or not np.isfinite(rate)
        or np.any(s <= 0)
        or np.any(k <= 0)
        or np.any(t < 0)
        or np.any(vol <= 0)
    ):
        raise ValueError(
            "Black inputs must be finite with positive spot/strike/IV and tau >= 0"
        )
    if not isinstance(is_call, (bool, np.bool_)):
        raise ValueError("is_call must be boolean")
    root_t = np.sqrt(t)
    width = vol * np.where(t > 0, root_t, 1.0)
    log_forward = np.log(s) - np.log(k) + (rate - q) * t
    d1 = log_forward / width + 0.5 * width
    d2 = log_forward / width - 0.5 * width
    sign = 1.0 if is_call else -1.0
    discount_s, discount_k = np.exp(-q * t), np.exp(-rate * t)
    price = sign * (s * discount_s * ndtr(sign * d1) - k * discount_k * ndtr(sign * d2))
    delta = sign * discount_s * ndtr(sign * d1)
    # Infinite squared d1 is a valid zero-density tail limit.
    with np.errstate(over="ignore"):
        vega = s * discount_s * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * root_t
    terminal_delta = np.where(s > k, 1.0, np.where(s < k, 0.0, 0.5)) - (not is_call)
    return (
        np.asarray(
            np.where(t > 0, np.maximum(price, 0), np.maximum(sign * (s - k), 0))
        ),
        np.asarray(np.where(t > 0, delta, terminal_delta)),
        np.asarray(vega),
    )


def surface_volatility(
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    tau: float,
    spot: ArrayLike,
    strike: float,
    *,
    rate: float = 0.0,
    dividend: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> FloatArray:
    """Interpolate log IV bilinearly at log(K/F)/sqrt(tau); flat outside by default.

    ``iv`` has shape ``(..., n_tenors, n_lkft)``; spots and dividends broadcast
    against its leading dimensions. Maturity must be strictly positive.
    """
    values, ts, ks = (np.asarray(a, dtype=float) for a in (iv, tenors, lkft))
    if (
        ts.ndim != 1
        or ks.ndim != 1
        or min(ts.size, ks.size) < 2
        or not np.isfinite(ts).all()
        or not np.isfinite(ks).all()
        or np.any(ts <= 0)
        or np.any(np.diff(ts) <= 0)
        or np.any(np.diff(ks) <= 0)
        or values.ndim < 2
        or values.shape[-2:] != (ts.size, ks.size)
        or not np.isfinite(values).all()
        or np.any(values <= 0)
    ):
        raise ValueError(
            "IV requires positive finite surfaces and strictly increasing tenor/lkft grids"
        )
    s, q = np.broadcast_arrays(
        np.asarray(spot, dtype=float), np.asarray(dividend, dtype=float)
    )
    if (
        not np.isfinite(tau)
        or tau <= 0
        or not np.isfinite(strike)
        or strike <= 0
        or not np.isfinite(rate)
        or not np.isfinite(s).all()
        or np.any(s <= 0)
        or not np.isfinite(q).all()
        or bounds not in ("flat", "raise")
    ):
        raise ValueError("invalid surface query or bounds policy")
    shape = np.broadcast_shapes(values.shape[:-2], s.shape)
    values = np.broadcast_to(values, shape + values.shape[-2:])
    coordinate = np.broadcast_to(
        (np.log(strike) - np.log(s) - (rate - q) * tau) / np.sqrt(tau), shape
    )
    if bounds == "raise" and (
        tau < ts[0]
        or tau > ts[-1]
        or np.any(coordinate < ks[0])
        or np.any(coordinate > ks[-1])
    ):
        raise ValueError("option query lies outside the IV grid")
    target_t = np.clip(tau, ts[0], ts[-1])
    target_k = np.clip(coordinate, ks[0], ks[-1])
    ti = int(np.clip(np.searchsorted(ts, target_t) - 1, 0, ts.size - 2))
    ki = np.clip(np.searchsorted(ks, target_k) - 1, 0, ks.size - 2)
    tw = (target_t - ts[ti]) / (ts[ti + 1] - ts[ti])
    kw = (target_k - ks[ki]) / (ks[ki + 1] - ks[ki])
    log_iv = np.log(values).reshape((-1, ts.size, ks.size))
    rows, nodes = np.arange(log_iv.shape[0]), ki.reshape(-1)
    low = (1 - kw.reshape(-1)) * log_iv[rows, ti, nodes] + kw.reshape(-1) * log_iv[
        rows, ti, nodes + 1
    ]
    high = (1 - kw.reshape(-1)) * log_iv[rows, ti + 1, nodes] + kw.reshape(-1) * log_iv[
        rows, ti + 1, nodes + 1
    ]
    return np.exp((1 - tw) * low + tw * high).reshape(shape)


@dataclass(frozen=True)
class SurfaceArbitrageDiagnostics:
    """Per-surface counts and VolGAN penalties on a common moneyness grid.

    Count and penalty arrays have the input IV's leading shape ``(...)``.
    Check counts are per surface; ``moneyness`` contains the common ``K/S`` grid.
    """

    calendar_count: NDArray[np.int64]
    call_count: NDArray[np.int64]
    butterfly_count: NDArray[np.int64]
    calendar_penalty: FloatArray
    call_penalty: FloatArray
    butterfly_penalty: FloatArray
    calendar_checks: int
    call_checks: int
    butterfly_checks: int
    moneyness: FloatArray
    interpolation: Literal["linear_iv_moneyness", "log_iv_lkft"] = "linear_iv_moneyness"
    tolerance: float = 1e-10

    @property
    def total_count(self) -> NDArray[np.int64]:
        """Return the sum of the three violation counts per surface."""
        return np.asarray(self.calendar_count + self.call_count + self.butterfly_count)

    @property
    def total_penalty(self) -> FloatArray:
        """Return the paper's total arbitrage penalty per surface."""
        return np.asarray(
            self.calendar_penalty + self.call_penalty + self.butterfly_penalty
        )


def surface_arbitrage_diagnostics(
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    rate: float = 0.0,
    moneyness: ArrayLike | None = None,
    tolerance: float = 1e-10,
    interpolation: Literal[
        "linear_iv_moneyness", "log_iv_lkft"
    ] = "linear_iv_moneyness",
) -> SurfaceArbitrageDiagnostics:
    """Evaluate VolGAN's three discrete static-arbitrage penalties and counts.

    ``iv`` has shape ``(..., T, K)`` on ``lkft = log(K/F)/sqrt(tau)``.
    For a non-dividend-paying asset and nonnegative constant ``rate``, interpolate
    onto common spot moneyness in the intersection of all tenor domains. The
    default ``linear_iv_moneyness`` interpolates IV levels linearly in ``K/S``,
    following the paper's grid construction. ``log_iv_lkft`` instead interpolates
    log IV in lkft, as in ``surface_volatility``. The default grid has ``K``
    geometrically spaced points; an explicit positive, increasing ``moneyness``
    grid must stay within that intersection.

    Relative Black calls with spot one give the calendar, call-monotonicity and
    butterfly-secant residuals in VolGAN, Eqs. (1)-(5):
    https://doi.org/10.1080/1350486X.2025.2471317
    Penalties sum unthresholded positive residuals. Counts extend the paper by
    counting residuals strictly above ``tolerance`` (zero gives strict signs).
    Only valid adjacent/interior stencils are checked, without extrapolation;
    these finite-grid diagnostics are not a certificate of absence of arbitrage.
    """
    values, ts, ks = (np.asarray(a, dtype=float) for a in (iv, tenors, lkft))
    if (
        ts.ndim != 1
        or ks.ndim != 1
        or ts.size < 2
        or ks.size < 3
        or not np.isfinite(ts).all()
        or not np.isfinite(ks).all()
        or np.any(ts <= 0)
        or np.any(np.diff(ts) <= 0)
        or np.any(np.diff(ks) <= 0)
        or values.ndim < 2
        or values.size == 0
        or values.shape[-2:] != (ts.size, ks.size)
        or not np.isfinite(values).all()
        or np.any(values <= 0)
    ):
        raise ValueError(
            "expected nonempty positive IV (...,T,K), at least two positive "
            "increasing tenors, and at least three increasing lkft nodes"
        )
    if np.ndim(rate) != 0 or not np.isfinite(rate) or rate < 0:
        raise ValueError("rate must be finite and nonnegative")
    if np.ndim(tolerance) != 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if interpolation not in ("linear_iv_moneyness", "log_iv_lkft"):
        raise ValueError("interpolation must be 'linear_iv_moneyness' or 'log_iv_lkft'")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        native = np.exp(ks[None, :] * np.sqrt(ts[:, None]) + rate * ts[:, None])
    if (
        not np.isfinite(native).all()
        or np.any(native <= 0)
        or np.any(np.diff(native, axis=-1) <= 0)
    ):
        raise ValueError(
            "tenor/lkft grids must give finite distinct positive moneyness"
        )
    lower, upper = float(native[:, 0].max()), float(native[:, -1].min())
    if lower >= upper:
        raise ValueError("tenor moneyness domains must have a common interval")
    grid = (
        np.geomspace(lower, upper, ks.size)
        if moneyness is None
        else np.asarray(moneyness, dtype=float).copy()
    )
    if (
        grid.ndim != 1
        or grid.size < 3
        or not np.isfinite(grid).all()
        or np.any(grid <= 0)
        or np.any(np.diff(grid) <= 0)
        or grid[0] < lower
        or grid[-1] > upper
    ):
        raise ValueError(
            "moneyness must have at least three positive increasing nodes "
            "inside all tenor domains"
        )

    # The same K/S across maturities is essential for the calendar constraint.
    regridded = np.empty(values.shape[:-1] + (grid.size,), dtype=float)
    interpolation_values = np.log(values) if interpolation == "log_iv_lkft" else values
    for tenor in range(ts.size):
        if interpolation == "linear_iv_moneyness":
            knots, coordinate = native[tenor], grid
        else:
            knots = ks
            coordinate = np.clip(
                (np.log(grid) - rate * ts[tenor]) / np.sqrt(ts[tenor]), ks[0], ks[-1]
            )
        left = np.clip(np.searchsorted(knots, coordinate) - 1, 0, ks.size - 2)
        weight = (coordinate - knots[left]) / (knots[left + 1] - knots[left])
        interpolated = (1 - weight) * np.take(
            interpolation_values[..., tenor, :], left, axis=-1
        ) + weight * np.take(interpolation_values[..., tenor, :], left + 1, axis=-1)
        regridded[..., tenor, :] = (
            np.exp(interpolated) if interpolation == "log_iv_lkft" else interpolated
        )
    calls = black_scholes(1.0, grid, ts[:, None], regridded, rate=rate, dividend=0.0)[0]
    slopes = np.diff(calls, axis=-1) / np.diff(grid)
    calendar = (
        ts[:-1, None] * (calls[..., :-1, :] - calls[..., 1:, :]) / np.diff(ts)[:, None]
    )
    butterfly = slopes[..., :-1] - slopes[..., 1:]
    if not all(np.isfinite(term).all() for term in (calendar, slopes, butterfly)):
        raise FloatingPointError("arbitrage constraint terms must be finite")

    def count(residual: FloatArray) -> NDArray[np.int64]:
        return np.asarray(np.sum(residual > tolerance, axis=(-2, -1)), dtype=np.int64)

    def penalty(residual: FloatArray) -> FloatArray:
        return np.asarray(np.maximum(residual, 0).sum(axis=(-2, -1)))

    return SurfaceArbitrageDiagnostics(
        calendar_count=count(calendar),
        call_count=count(slopes),
        butterfly_count=count(butterfly),
        calendar_penalty=penalty(calendar),
        call_penalty=penalty(slopes),
        butterfly_penalty=penalty(butterfly),
        calendar_checks=int((ts.size - 1) * grid.size),
        call_checks=int(ts.size * (grid.size - 1)),
        butterfly_checks=int(ts.size * (grid.size - 2)),
        moneyness=grid,
        interpolation=interpolation,
        tolerance=float(tolerance),
    )


@dataclass(frozen=True)
class OptionLeg:
    """Fixed-strike European option; expiry uses the simulation's year clock."""

    asset: int
    strike: float
    expiry: float
    quantity: float
    is_call: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.asset, bool)
            or not isinstance(self.asset, (int, np.integer))
            or self.asset < 0
        ):
            raise ValueError("asset must be a nonnegative integer")
        if (
            not np.isfinite([self.strike, self.expiry, self.quantity]).all()
            or self.strike <= 0
            or self.expiry < 0
        ):
            raise ValueError(
                "option strike must be positive; expiry/quantity must be finite"
            )
        if not isinstance(self.is_call, (bool, np.bool_)):
            raise ValueError("is_call must be boolean")


@dataclass(frozen=True)
class Portfolio:
    """Option legs and fixed spot units; asset zero is the index."""

    options: tuple[OptionLeg, ...]
    spot_units: FloatArray
    name: str = "portfolio"

    def __post_init__(self) -> None:
        units = np.array(self.spot_units, dtype=float, copy=True)
        if units.ndim != 1 or units.size == 0 or not np.isfinite(units).all():
            raise ValueError("spot_units must be a nonempty finite vector")
        options = tuple(self.options)
        if any(
            not isinstance(leg, OptionLeg) or leg.asset >= units.size for leg in options
        ):
            raise ValueError("each option must reference an asset in spot_units")
        units.setflags(write=False)
        object.__setattr__(self, "spot_units", units)
        object.__setattr__(self, "options", options)


def gross_vega01(
    portfolio: Portfolio,
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float,
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> float:
    """Return gross option vega for a one-vol-point parallel IV move.

    Absolute leg vegas are added, so offsetting vega hedges do not cancel. Spot
    holdings have zero vega and are deliberately excluded.
    """
    s, surfaces = np.asarray(spots, dtype=float), np.asarray(iv, dtype=float)
    q = np.broadcast_to(np.asarray(dividends, dtype=float), portfolio.spot_units.shape)
    if (
        s.ndim != 1
        or s.shape != portfolio.spot_units.shape
        or surfaces.shape[:-2] != s.shape
        or not np.isfinite(s).all()
        or np.any(s <= 0)
        or not np.isfinite(time)
        or time < 0
        or not np.isfinite(rate)
        or not np.isfinite(q).all()
    ):
        raise ValueError("spots/IV must be a finite current valuation state")
    result = 0.0
    for leg in portfolio.options:
        remaining = leg.expiry - time
        if remaining < -1e-12:
            raise ValueError("cannot compute current vega after option expiry")
        if remaining <= 1e-12:
            continue
        volatility = surface_volatility(
            surfaces[leg.asset],
            tenors,
            lkft,
            remaining,
            s[leg.asset],
            leg.strike,
            rate=rate,
            dividend=q[leg.asset],
            bounds=bounds,
        )
        vega = black_scholes(
            s[leg.asset],
            leg.strike,
            remaining,
            volatility,
            rate=rate,
            dividend=q[leg.asset],
            is_call=leg.is_call,
        )[2]
        result += abs(leg.quantity) * float(vega)
    return 0.01 * result


def normalize_gross_vega01(
    portfolio: Portfolio,
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float,
    target: float = 1.0,
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> Portfolio:
    """Scale every holding uniformly to the requested gross vega01."""
    if not np.isfinite(target) or target <= 0:
        raise ValueError("target gross vega01 must be finite and positive")
    current = gross_vega01(
        portfolio,
        spots,
        iv,
        tenors,
        lkft,
        time=time,
        rate=rate,
        dividends=dividends,
        bounds=bounds,
    )
    if not np.isfinite(current) or current <= np.finfo(float).eps:
        raise ValueError("portfolio must have positive gross vega01")
    scale = target / current
    options = tuple(
        OptionLeg(
            leg.asset,
            leg.strike,
            leg.expiry,
            leg.quantity * scale,
            leg.is_call,
        )
        for leg in portfolio.options
    )
    return Portfolio(options, portfolio.spot_units * scale, portfolio.name)


def surface_portfolio_values(
    portfolio: Portfolio,
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float,
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> FloatArray:
    """Value holdings at ``time``; spots (..., A), IV (..., A, T, K).

    Expiring options pay intrinsic value. Later valuation is rejected because
    settlement-spot histories are unavailable; use a horizon at or before expiry.
    """
    s, surfaces = np.asarray(spots, dtype=float), np.asarray(iv, dtype=float)
    q = np.broadcast_to(np.asarray(dividends, dtype=float), portfolio.spot_units.shape)
    if (
        s.ndim < 1
        or s.shape[-1] != portfolio.spot_units.size
        or surfaces.shape[:-2] != s.shape
        or not np.isfinite(s).all()
        or np.any(s <= 0)
        or not np.isfinite(time)
        or time < 0
        or not np.isfinite(q).all()
    ):
        raise ValueError("spots/IV must have matching leading and asset dimensions")
    result = np.sum(s * portfolio.spot_units, axis=-1)
    for leg in portfolio.options:
        remaining = leg.expiry - time
        if remaining < -1e-12:
            raise ValueError(
                "cannot value after option expiry without settlement history"
            )
        if remaining <= 1e-12:
            unit_value = np.maximum(
                (1 if leg.is_call else -1) * (s[..., leg.asset] - leg.strike), 0
            )
        else:
            vol = surface_volatility(
                surfaces[..., leg.asset, :, :],
                tenors,
                lkft,
                remaining,
                s[..., leg.asset],
                leg.strike,
                rate=rate,
                dividend=q[leg.asset],
                bounds=bounds,
            )
            unit_value = black_scholes(
                s[..., leg.asset],
                leg.strike,
                remaining,
                vol,
                rate=rate,
                dividend=q[leg.asset],
                is_call=leg.is_call,
            )[0]
        result = result + leg.quantity * unit_value
    return np.asarray(result)


def _portfolio_market(
    spots: ArrayLike,
    iv: ArrayLike,
    dividends: ArrayLike,
    *,
    time: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate and return one current multi-asset valuation state."""
    s, surfaces = np.asarray(spots, dtype=float), np.asarray(iv, dtype=float)
    if (
        s.ndim != 1
        or s.size == 0
        or surfaces.ndim != 3
        or surfaces.shape[:-2] != s.shape
        or not np.isfinite(s).all()
        or np.any(s <= 0)
        or not np.isfinite(surfaces).all()
        or np.any(surfaces <= 0)
        or not np.isfinite(time)
        or time < 0
    ):
        raise ValueError("expected positive finite spots/IV and nonnegative time")
    q = np.broadcast_to(np.asarray(dividends, dtype=float), s.shape)
    if not np.isfinite(q).all():
        raise ValueError("dividends must be finite and broadcast to the spot vector")
    return s, surfaces, q


def _portfolio_asset(asset: int, size: int, label: str = "asset") -> int:
    """Validate one asset index."""
    if (
        isinstance(asset, bool)
        or not isinstance(asset, (int, np.integer))
        or not 0 <= asset < size
    ):
        raise ValueError(f"{label} must reference the spot vector")
    return int(asset)


def _portfolio_tenor(tenor: float, label: str = "tenor") -> float:
    """Validate one positive option tenor."""
    if not np.isscalar(tenor) or not np.isfinite(tenor) or tenor <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return float(tenor)


def _vega_basis(value: str) -> Literal["absolute", "relative"]:
    """Validate the IV-shock coordinate used for vega matching."""
    if value not in {"absolute", "relative"}:
        raise ValueError("vega_basis must be 'absolute' or 'relative'")
    return value


def _option_state(
    surface: FloatArray,
    tenors: ArrayLike,
    lkft: ArrayLike,
    spot: float,
    strike: float,
    tenor: float,
    *,
    rate: float,
    dividend: float,
    is_call: bool,
    bounds: Literal["flat", "raise"],
) -> tuple[float, float, float]:
    """Return one option's Black delta, vega and interpolated volatility."""
    volatility = float(
        surface_volatility(
            surface,
            tenors,
            lkft,
            tenor,
            spot,
            strike,
            rate=rate,
            dividend=dividend,
            bounds=bounds,
        )
    )
    _, delta, vega = black_scholes(
        spot,
        strike,
        tenor,
        volatility,
        rate=rate,
        dividend=dividend,
        is_call=is_call,
    )
    return float(delta), float(vega), volatility


def _matched_vega(
    vega: float, volatility: float, basis: Literal["absolute", "relative"]
) -> float:
    """Return sensitivity to an absolute-IV or log-IV move."""
    exposure = vega * (volatility if basis == "relative" else 1.0)
    if not np.isfinite(exposure) or exposure <= np.finfo(float).eps:
        raise ValueError("option has zero matched-vega exposure")
    return float(exposure)


def _delta_hedged(
    size: int,
    legs: list[tuple[OptionLeg, float]],
    name: str,
) -> Portfolio:
    """Create a portfolio with a separate fixed Black-delta hedge per asset."""
    units = np.zeros(size)
    for leg, delta in legs:
        units[leg.asset] -= leg.quantity * delta
    return Portfolio(tuple(leg for leg, _ in legs), units, name)


def _atm_straddle_state(
    surface: FloatArray,
    tenors: ArrayLike,
    lkft: ArrayLike,
    spot: float,
    tenor: float,
    *,
    rate: float,
    dividend: float,
    bounds: Literal["flat", "raise"],
) -> tuple[float, float, float, float]:
    """Return strike, delta, vega and IV for one ATM-forward straddle."""
    strike = float(spot * np.exp((rate - dividend) * tenor))
    call = _option_state(
        surface,
        tenors,
        lkft,
        spot,
        strike,
        tenor,
        rate=rate,
        dividend=dividend,
        is_call=True,
        bounds=bounds,
    )
    put = _option_state(
        surface,
        tenors,
        lkft,
        spot,
        strike,
        tenor,
        rate=rate,
        dividend=dividend,
        is_call=False,
        bounds=bounds,
    )
    return strike, call[0] + put[0], call[1] + put[1], call[2]


def _delta_strike(
    surface: FloatArray,
    tenors: ArrayLike,
    lkft: ArrayLike,
    spot: float,
    tenor: float,
    option_delta: float,
    *,
    rate: float,
    dividend: float,
    is_call: bool,
    bounds: Literal["flat", "raise"],
) -> float:
    """Solve a fixed strike for an absolute Black spot delta."""
    coordinates = np.asarray(lkft, dtype=float)
    maturities = np.asarray(tenors, dtype=float)
    if (
        not np.isscalar(option_delta)
        or not np.isfinite(option_delta)
        or not 0 < option_delta < 1
    ):
        raise ValueError("option_delta must lie strictly between zero and one")
    if (
        coordinates.ndim != 1
        or coordinates.size < 2
        or not np.isfinite(coordinates).all()
        or np.any(np.diff(coordinates) <= 0)
        or maturities.ndim != 1
        or maturities.size < 2
        or tenor < maturities[0]
        or tenor > maturities[-1]
    ):
        raise ValueError("delta strike requires tenor and lkft inside the native grid")
    root_t = np.sqrt(tenor)

    def strike(coordinate: float) -> float:
        return float(spot * np.exp((rate - dividend) * tenor + coordinate * root_t))

    target = option_delta if is_call else -option_delta

    def residual(coordinate: float) -> float:
        k = strike(coordinate)
        delta = _option_state(
            surface,
            maturities,
            coordinates,
            spot,
            k,
            tenor,
            rate=rate,
            dividend=dividend,
            is_call=is_call,
            # Flat endpoint handling both implements the requested flat policy
            # outside support and avoids rejecting a native bound due only to
            # the exp/log round trip used to reconstruct its strike.
            bounds="flat",
        )[0]
        return delta - target

    low, high = float(coordinates[0]), float(coordinates[-1])
    low_residual, high_residual = residual(low), residual(high)
    if low_residual == 0:
        return strike(low)
    if high_residual == 0:
        return strike(high)
    if low_residual * high_residual > 0 and bounds == "flat":
        step = max(high - low, 0.5)
        for _ in range(8):
            low, high = low - step, high + step
            low_residual, high_residual = residual(low), residual(high)
            if low_residual * high_residual <= 0:
                break
            step *= 2
    if low_residual * high_residual > 0:
        raise ValueError("target option delta lies outside the native lkft support")
    coordinate = brentq(residual, low, high, xtol=1e-14, rtol=1e-14)
    return strike(float(coordinate))


def _wing_strike(
    surface: FloatArray,
    tenors: ArrayLike,
    lkft: ArrayLike,
    spot: float,
    tenor: float,
    wing_delta: float,
    wing_lkft: float | None,
    *,
    rate: float,
    dividend: float,
    is_call: bool,
    bounds: Literal["flat", "raise"],
) -> float:
    """Return a delta-selected or fixed-lkft wing strike."""
    if wing_lkft is None:
        return _delta_strike(
            surface,
            tenors,
            lkft,
            spot,
            tenor,
            wing_delta,
            rate=rate,
            dividend=dividend,
            is_call=is_call,
            bounds=bounds,
        )
    if (
        isinstance(wing_lkft, (bool, np.bool_))
        or not np.isscalar(wing_lkft)
        or not np.isfinite(wing_lkft)
        or wing_lkft <= 0
    ):
        raise ValueError("wing_lkft must be finite and positive")
    coordinate = float(wing_lkft) if is_call else -float(wing_lkft)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        strike = spot * np.exp((rate - dividend) * tenor + coordinate * np.sqrt(tenor))
    if not np.isfinite(strike) or strike <= 0:
        raise ValueError("wing_lkft produces an invalid strike")
    return float(strike)


def delta_hedged_atm_straddle(
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float = 0.0,
    tenor: float = 0.25,
    asset: int = 1,
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> Portfolio:
    """Return a long ATM-forward straddle with a fixed Black-delta spot hedge."""
    s, surfaces, q = _portfolio_market(spots, iv, dividends, time=time)
    asset = _portfolio_asset(asset, s.size)
    tenor = _portfolio_tenor(tenor)
    strike, delta, _, _ = _atm_straddle_state(
        surfaces[asset],
        tenors,
        lkft,
        float(s[asset]),
        tenor,
        rate=rate,
        dividend=float(q[asset]),
        bounds=bounds,
    )
    quantity = 1.0
    legs = [
        (
            OptionLeg(asset, strike, time + tenor, quantity, is_call),
            _option_state(
                surfaces[asset],
                tenors,
                lkft,
                float(s[asset]),
                strike,
                tenor,
                rate=rate,
                dividend=float(q[asset]),
                is_call=is_call,
                bounds=bounds,
            )[0],
        )
        for is_call in (True, False)
    ]
    # Use the independently priced leg deltas above; ``delta`` documents that
    # the package is the complete call-plus-put ATM-forward straddle.
    if not np.isfinite(delta):
        raise FloatingPointError("ATM-forward straddle delta must be finite")
    return _delta_hedged(s.size, legs, f"delta_hedged_atm_straddle_asset_{asset}")


def vega_matched_straddle_spread(
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float = 0.0,
    tenor: float = 0.25,
    long_asset: int = 1,
    short_asset: int = 0,
    vega_basis: Literal["absolute", "relative"] = "absolute",
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> Portfolio:
    """Return long/short ATM-forward straddles matched in the selected vega."""
    s, surfaces, q = _portfolio_market(spots, iv, dividends, time=time)
    long_asset = _portfolio_asset(long_asset, s.size, "long_asset")
    short_asset = _portfolio_asset(short_asset, s.size, "short_asset")
    if long_asset == short_asset:
        raise ValueError("long_asset and short_asset must be distinct")
    tenor = _portfolio_tenor(tenor)
    basis = _vega_basis(vega_basis)
    states = {}
    for asset in (long_asset, short_asset):
        states[asset] = _atm_straddle_state(
            surfaces[asset],
            tenors,
            lkft,
            float(s[asset]),
            tenor,
            rate=rate,
            dividend=float(q[asset]),
            bounds=bounds,
        )
    long_exposure = _matched_vega(states[long_asset][2], states[long_asset][3], basis)
    short_exposure = _matched_vega(
        states[short_asset][2], states[short_asset][3], basis
    )
    quantities = {long_asset: 1.0, short_asset: -long_exposure / short_exposure}
    legs: list[tuple[OptionLeg, float]] = []
    for asset in (long_asset, short_asset):
        strike = states[asset][0]
        for is_call in (True, False):
            delta = _option_state(
                surfaces[asset],
                tenors,
                lkft,
                float(s[asset]),
                strike,
                tenor,
                rate=rate,
                dividend=float(q[asset]),
                is_call=is_call,
                bounds=bounds,
            )[0]
            legs.append(
                (
                    OptionLeg(
                        asset,
                        strike,
                        time + tenor,
                        quantities[asset],
                        is_call,
                    ),
                    delta,
                )
            )
    return _delta_hedged(
        s.size,
        legs,
        f"vega_matched_straddle_spread_{long_asset}_vs_{short_asset}",
    )


def vega_matched_risk_reversal(
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float = 0.0,
    tenor: float = 0.25,
    asset: int = 1,
    wing_delta: float = 0.25,
    wing_lkft: float | None = None,
    vega_basis: Literal["absolute", "relative"] = "absolute",
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> Portfolio:
    """Return a vega-matched long-put/short-call wing package.

    By default, strikes solve ``abs(spot delta) == wing_delta``. Supplying
    ``wing_lkft`` instead selects symmetric coordinates
    ``log(K/F(tau)) / sqrt(tau) = ±wing_lkft``. With flat bounds, endpoint IV
    extends beyond native lkft support when needed. A fixed spot holding removes
    the package's inception Black delta.
    """
    s, surfaces, q = _portfolio_market(spots, iv, dividends, time=time)
    asset = _portfolio_asset(asset, s.size)
    tenor = _portfolio_tenor(tenor)
    basis = _vega_basis(vega_basis)
    states = {}
    for is_call in (False, True):
        strike = _wing_strike(
            surfaces[asset],
            tenors,
            lkft,
            float(s[asset]),
            tenor,
            wing_delta,
            wing_lkft,
            rate=rate,
            dividend=float(q[asset]),
            is_call=is_call,
            bounds=bounds,
        )
        states[is_call] = (
            strike,
            *_option_state(
                surfaces[asset],
                tenors,
                lkft,
                float(s[asset]),
                strike,
                tenor,
                rate=rate,
                dividend=float(q[asset]),
                is_call=is_call,
                bounds=bounds,
            ),
        )
    put_exposure = _matched_vega(states[False][2], states[False][3], basis)
    call_exposure = _matched_vega(states[True][2], states[True][3], basis)
    quantities = {False: 1.0, True: -put_exposure / call_exposure}
    legs = [
        (
            OptionLeg(
                asset,
                states[is_call][0],
                time + tenor,
                quantities[is_call],
                is_call,
            ),
            states[is_call][1],
        )
        for is_call in (False, True)
    ]
    return _delta_hedged(s.size, legs, f"vega_matched_risk_reversal_asset_{asset}")


def vega_matched_volatility_butterfly(
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float = 0.0,
    tenor: float = 0.25,
    asset: int = 1,
    wing_delta: float = 0.25,
    wing_lkft: float | None = None,
    vega_basis: Literal["absolute", "relative"] = "absolute",
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> Portfolio:
    """Return equal-vega wings versus a short ATM straddle.

    By default, the wings have equal absolute Black spot delta. Supplying
    ``wing_lkft`` instead fixes them at symmetric maturity-adjusted
    log-forward-moneyness coordinates. The long put and call wings contribute
    equal selected-basis vega, and the short ATM-forward straddle removes their
    combined vega. A fixed spot holding removes the package's inception delta.
    """
    s, surfaces, q = _portfolio_market(spots, iv, dividends, time=time)
    asset = _portfolio_asset(asset, s.size)
    tenor = _portfolio_tenor(tenor)
    basis = _vega_basis(vega_basis)
    wing_states = {}
    for is_call in (False, True):
        strike = _wing_strike(
            surfaces[asset],
            tenors,
            lkft,
            float(s[asset]),
            tenor,
            wing_delta,
            wing_lkft,
            rate=rate,
            dividend=float(q[asset]),
            is_call=is_call,
            bounds=bounds,
        )
        wing_states[is_call] = (
            strike,
            *_option_state(
                surfaces[asset],
                tenors,
                lkft,
                float(s[asset]),
                strike,
                tenor,
                rate=rate,
                dividend=float(q[asset]),
                is_call=is_call,
                bounds=bounds,
            ),
        )
    put_exposure = _matched_vega(wing_states[False][2], wing_states[False][3], basis)
    call_exposure = _matched_vega(wing_states[True][2], wing_states[True][3], basis)
    call_quantity = put_exposure / call_exposure
    atm_strike, _, atm_vega, atm_volatility = _atm_straddle_state(
        surfaces[asset],
        tenors,
        lkft,
        float(s[asset]),
        tenor,
        rate=rate,
        dividend=float(q[asset]),
        bounds=bounds,
    )
    atm_exposure = _matched_vega(atm_vega, atm_volatility, basis)
    atm_quantity = -(put_exposure + call_quantity * call_exposure) / atm_exposure
    legs: list[tuple[OptionLeg, float]] = []
    for is_call, quantity in ((False, 1.0), (True, call_quantity)):
        legs.append(
            (
                OptionLeg(
                    asset,
                    wing_states[is_call][0],
                    time + tenor,
                    quantity,
                    is_call,
                ),
                wing_states[is_call][1],
            )
        )
    for is_call in (True, False):
        delta = _option_state(
            surfaces[asset],
            tenors,
            lkft,
            float(s[asset]),
            atm_strike,
            tenor,
            rate=rate,
            dividend=float(q[asset]),
            is_call=is_call,
            bounds=bounds,
        )[0]
        legs.append(
            (
                OptionLeg(
                    asset,
                    atm_strike,
                    time + tenor,
                    atm_quantity,
                    is_call,
                ),
                delta,
            )
        )
    return _delta_hedged(
        s.size, legs, f"vega_matched_volatility_butterfly_asset_{asset}"
    )


def vega_matched_straddle_calendar(
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float = 0.0,
    short_tenor: float = 0.25,
    long_tenor: float = 0.5,
    asset: int = 1,
    vega_basis: Literal["absolute", "relative"] = "absolute",
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> Portfolio:
    """Return a long-back/short-front vega-matched ATM-forward straddle calendar."""
    s, surfaces, q = _portfolio_market(spots, iv, dividends, time=time)
    asset = _portfolio_asset(asset, s.size)
    short_tenor = _portfolio_tenor(short_tenor, "short_tenor")
    long_tenor = _portfolio_tenor(long_tenor, "long_tenor")
    if long_tenor <= short_tenor:
        raise ValueError("long_tenor must exceed short_tenor")
    basis = _vega_basis(vega_basis)
    states = {}
    for tenor in (short_tenor, long_tenor):
        states[tenor] = _atm_straddle_state(
            surfaces[asset],
            tenors,
            lkft,
            float(s[asset]),
            tenor,
            rate=rate,
            dividend=float(q[asset]),
            bounds=bounds,
        )
    short_exposure = _matched_vega(
        states[short_tenor][2], states[short_tenor][3], basis
    )
    long_exposure = _matched_vega(states[long_tenor][2], states[long_tenor][3], basis)
    quantities = {
        short_tenor: -long_exposure / short_exposure,
        long_tenor: 1.0,
    }
    legs: list[tuple[OptionLeg, float]] = []
    for tenor in (short_tenor, long_tenor):
        strike = states[tenor][0]
        for is_call in (True, False):
            delta = _option_state(
                surfaces[asset],
                tenors,
                lkft,
                float(s[asset]),
                strike,
                tenor,
                rate=rate,
                dividend=float(q[asset]),
                is_call=is_call,
                bounds=bounds,
            )[0]
            legs.append(
                (
                    OptionLeg(
                        asset,
                        strike,
                        time + tenor,
                        quantities[tenor],
                        is_call,
                    ),
                    delta,
                )
            )
    return _delta_hedged(s.size, legs, f"vega_matched_straddle_calendar_asset_{asset}")


def delta_gamma_vega_hedged_short_put(
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float = 0.0,
    tenor: float = 0.5,
    hedge_tenor: float = 1 / 12,
    asset: int = 1,
    put_delta: float = 0.25,
    vega_basis: Literal["absolute", "relative"] = "absolute",
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> Portfolio:
    """Return a short downside put hedged to zero Black delta, gamma and vega.

    One put at ``tenor`` is sold at the strike solving
    ``abs(spot delta) == put_delta``. ATM-forward calls at ``tenor`` and
    ``hedge_tenor`` jointly remove its selected-basis vega and Black gamma,
    and a fixed spot holding removes the remaining inception delta.
    """
    s, surfaces, q = _portfolio_market(spots, iv, dividends, time=time)
    asset = _portfolio_asset(asset, s.size)
    tenor = _portfolio_tenor(tenor)
    hedge_tenor = _portfolio_tenor(hedge_tenor, "hedge_tenor")
    if hedge_tenor >= tenor:
        raise ValueError("hedge_tenor must be shorter than tenor")
    basis = _vega_basis(vega_basis)
    spot, dividend = float(s[asset]), float(q[asset])
    put_strike = _delta_strike(
        surfaces[asset],
        tenors,
        lkft,
        spot,
        tenor,
        put_delta,
        rate=rate,
        dividend=dividend,
        is_call=False,
        bounds=bounds,
    )
    specifications = (
        (put_strike, tenor, False),
        (float(spot * np.exp((rate - dividend) * tenor)), tenor, True),
        (float(spot * np.exp((rate - dividend) * hedge_tenor)), hedge_tenor, True),
    )
    states = []
    for strike, maturity, is_call in specifications:
        delta, vega, volatility = _option_state(
            surfaces[asset],
            tenors,
            lkft,
            spot,
            strike,
            maturity,
            rate=rate,
            dividend=dividend,
            is_call=is_call,
            bounds=bounds,
        )
        # Black gamma equals vega / (S^2 sigma tau), including dividends.
        gamma = vega / (spot**2 * volatility * maturity)
        exposure = _matched_vega(vega, volatility, basis)
        states.append((strike, maturity, is_call, delta, exposure, gamma))
    hedges = np.array(
        [[state[4] for state in states[1:]], [state[5] for state in states[1:]]]
    )
    target = np.array([states[0][4], states[0][5]])
    try:
        quantities = (-1.0, *np.linalg.solve(hedges, target))
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "ATM call hedges cannot neutralize put vega and gamma"
        ) from error
    if not np.isfinite(quantities).all():
        raise FloatingPointError("hedge quantities must be finite")
    legs = [
        (
            OptionLeg(asset, strike, time + maturity, float(quantity), is_call),
            delta,
        )
        for (strike, maturity, is_call, delta, _, _), quantity in zip(
            states, quantities, strict=True
        )
    ]
    return _delta_hedged(
        s.size, legs, f"delta_gamma_vega_hedged_short_put_asset_{asset}"
    )


def vega_matched_straddle(
    spots: ArrayLike,
    iv: ArrayLike,
    tenors: ArrayLike,
    lkft: ArrayLike,
    *,
    time: float = 0.0,
    tenor: float = 0.25,
    name_asset: int = 1,
    reference_asset: int = 0,
    vega_basis: Literal["absolute", "relative"] = "absolute",
    rate: float = 0.0,
    dividends: ArrayLike = 0.0,
    bounds: Literal["flat", "raise"] = "flat",
) -> Portfolio:
    """Long reference ATM-forward straddle, short name vega, hedge Black delta.

    ``absolute`` matches sensitivity to a common IV-level change. ``relative``
    matches sensitivity to a common log-IV change by weighting Black vega by
    the option's current implied volatility.
    """
    s = np.asarray(spots, dtype=float)
    if (
        s.ndim != 1
        or s.size < 2
        or isinstance(name_asset, bool)
        or not isinstance(name_asset, (int, np.integer))
        or not 0 < name_asset < s.size
    ):
        raise ValueError("name_asset must reference a single name in a spot vector")
    portfolio = vega_matched_straddle_spread(
        spots,
        iv,
        tenors,
        lkft,
        time=time,
        tenor=tenor,
        long_asset=reference_asset,
        short_asset=name_asset,
        vega_basis=vega_basis,
        rate=rate,
        dividends=dividends,
        bounds=bounds,
    )
    return Portfolio(
        portfolio.options,
        portfolio.spot_units,
        f"vega_matched_straddle_name_{name_asset}",
    )

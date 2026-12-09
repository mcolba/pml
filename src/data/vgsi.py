"""Validated VGSI archives and date-batched, one-day forecasting features."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch.utils.data import DataLoader, TensorDataset

from src.garch import GARCH11

if TYPE_CHECKING:
    from vol_risk.vol_sim.vgsi_engine import VGSIEngineConfig
    from vol_risk.vol_sim.vgsi_market import MarketSnapshot

FloatArray = NDArray[np.float64]

VOLATILITY_CONDITION_METHODS = (
    "bipower_variation",
    "ewma_volatility",
    "garch_volatility",
    "realised_volatility",
)


@dataclass(frozen=True)
class VGSIPath:
    """One path with date observations and optional transition innovations.

    ``spots``, ``iv`` and ``states`` have date axis ``T``. When present,
    ``gaussian_iid`` and ``vg_clock_uniform`` have transition axis ``T - 1``;
    transition row ``i`` maps source date ``i`` to destination date ``i + 1``.
    Asset zero is the index.
    """

    times: FloatArray
    spots: FloatArray
    iv: FloatArray
    tenors: FloatArray
    lkft: FloatArray
    states: FloatArray
    config: dict[str, Any]
    metadata: dict[str, Any]
    gaussian_iid: FloatArray | None = None
    vg_clock_uniform: FloatArray | None = None
    shared_nig_uniform: FloatArray | None = None
    allow_missing_iv: bool = False

    def __post_init__(self) -> None:
        if self.times.ndim != 1 or len(self.times) < 2:
            raise ValueError(
                "times must be a one-dimensional array with at least two dates"
            )
        if (
            self.spots.ndim != 2
            or self.spots.shape[0] != len(self.times)
            or self.spots.shape[1] < 2
        ):
            raise ValueError(
                "spots must have shape (dates, assets), including an index and a name"
            )
        n_dates, n_assets = self.spots.shape
        for label, grid in (("tenors", self.tenors), ("lkft", self.lkft)):
            if grid.ndim != 1 or not grid.size or np.any(np.diff(grid) <= 0):
                raise ValueError(
                    f"{label} must be a nonempty, strictly increasing one-dimensional grid"
                )
        if self.iv.shape != (n_dates, n_assets, len(self.tenors), len(self.lkft)):
            raise ValueError("iv must have shape (dates, assets, tenors, lkft nodes)")
        if self.states.shape != (n_dates, 4 * n_assets):
            raise ValueError("states must have shape (dates, 4 * assets)")
        if (self.gaussian_iid is None) != (self.vg_clock_uniform is None):
            raise ValueError(
                "gaussian_iid and vg_clock_uniform must either both be present "
                "or both be absent"
            )
        if self.gaussian_iid is not None:
            if self.gaussian_iid.shape != (n_dates - 1, 5 * n_assets):
                raise ValueError(
                    "gaussian_iid must have shape (transitions, 5 * assets)"
                )
            if not np.isfinite(self.gaussian_iid).all():
                raise ValueError("gaussian_iid must contain only finite values")
        if self.vg_clock_uniform is not None:
            if self.vg_clock_uniform.shape != (n_dates - 1, n_assets):
                raise ValueError(
                    "vg_clock_uniform must have shape (transitions, assets)"
                )
            if (
                not np.isfinite(self.vg_clock_uniform).all()
                or np.any(self.vg_clock_uniform < 0)
                or np.any(self.vg_clock_uniform > 1)
            ):
                raise ValueError(
                    "vg_clock_uniform must lie in the closed unit interval"
                )
        if self.shared_nig_uniform is not None:
            if self.shared_nig_uniform.shape != (n_dates - 1,):
                raise ValueError("shared_nig_uniform must have shape (transitions,)")
            if (
                not np.isfinite(self.shared_nig_uniform).all()
                or np.any(self.shared_nig_uniform < 0)
                or np.any(self.shared_nig_uniform > 1)
            ):
                raise ValueError(
                    "shared_nig_uniform must lie in the closed unit interval"
                )
        for key in ("beta", "residuals"):
            if key in self.config and len(self.config[key]) != n_assets - 1:
                raise ValueError(
                    f"config.{key} disagrees with the number of single names"
                )
        for label in ("times", "spots", "tenors", "lkft", "states"):
            if not np.isfinite(getattr(self, label)).all():
                raise ValueError(f"{label} must contain only finite values")
        if self.allow_missing_iv:
            if np.isinf(self.iv).any() or np.any(self.iv[np.isfinite(self.iv)] <= 0):
                raise ValueError(
                    "finite IVs must be strictly positive and IVs cannot be infinite"
                )
        elif not np.isfinite(self.iv).all():
            raise ValueError("iv must contain only finite values")
        if (
            np.any(self.spots <= 0)
            or np.any(self.tenors <= 0)
            or (not self.allow_missing_iv and np.any(self.iv <= 0))
        ):
            raise ValueError("spots, IVs and tenors must be strictly positive")
        if self.times[0] < 0 or not np.allclose(
            np.diff(self.times), self.dt, rtol=1e-9, atol=1e-12
        ):
            raise ValueError(
                "times must be nonnegative and regularly spaced by config.dt"
            )
        grid = self.config.get("grid", {})
        if grid.get("moneyness_type", "lkft") != "lkft":
            raise ValueError("only lkft = log(K/F) / sqrt(tau) grids are supported")
        for key, values in (("taus", self.tenors), ("moneyness", self.lkft)):
            if key in grid and not np.array_equal(np.asarray(grid[key]), values):
                raise ValueError(
                    f"stored {key} grid disagrees with the archived configuration"
                )

    @property
    def dt(self) -> float:
        """Return the archived time step in model years."""
        value = self.config.get("dt")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("config.dt must be finite and positive")
        return float(value)

    def engine_config(self) -> VGSIEngineConfig:
        """Restore archived dynamics; migrate obsolete FFT spacing to the current oracle API."""
        return self._engine_config

    @cached_property
    def _engine_config(self) -> VGSIEngineConfig:
        from vol_risk.models.vg_base import VGParams
        from vol_risk.models.vg_term import AdditiveVGScaling
        from vol_risk.vol_sim.vgsi_engine import (
            FactorConfig,
            VGSIEngineConfig,
            var_params_from_settings,
        )
        from vol_risk.vol_sim.vgsi_fft import vgsi_fft_from_settings
        from vol_risk.vol_sim.vgsi_shocks import ResidualDependenceConfig
        from vol_risk.vol_surface.moneyness import MoneynessGrid

        def factor(settings: dict[str, Any]) -> FactorConfig:
            return FactorConfig(
                **{
                    **settings,
                    "reference": VGParams(**settings["reference"]),
                    "dynamics": var_params_from_settings(settings["dynamics"]),
                }
            )

        settings = self.config.copy()
        residual_dependence = settings.get("residual_dependence")
        if isinstance(residual_dependence, dict):
            settings["residual_dependence"] = ResidualDependenceConfig(
                **residual_dependence
            )
        fft = settings["fft"].copy()
        if "log_strike_step" in fft:
            fft.pop("log_strike_step")
            warnings.warn(
                "Archived fixed FFT spacing is obsolete; oracle spacing uses its current aliasing tolerance.",
                RuntimeWarning,
            )
        settings.update(
            index=factor(settings["index"]),
            residuals=tuple(factor(value) for value in settings["residuals"]),
            beta=tuple(settings["beta"]),
            scaling=AdditiveVGScaling(**settings["scaling"]),
            grid=MoneynessGrid(**settings["grid"]),
            fft=vgsi_fft_from_settings(fft),
        )
        return VGSIEngineConfig(**settings)

    def snapshot(self, origin: int) -> MarketSnapshot:
        """Return a copied oracle checkpoint at the raw date index ``origin``."""
        if (
            isinstance(origin, bool)
            or not isinstance(origin, (int, np.integer))
            or not 0 <= origin < len(self.times)
        ):
            raise ValueError("origin must index a date in the loaded path")
        from vol_risk.vol_sim.vgsi_market import MarketSnapshot

        return MarketSnapshot(
            time=float(self.times[origin]),
            index_spot=float(self.spots[origin, 0]),
            name_spot=self.spots[origin, 1:].copy(),
            state=self.states[origin].copy(),
        )


def load_vgsi_path(
    file_path: str | Path, *, allow_missing_iv: bool = False
) -> VGSIPath:
    """Load one generated NPZ without pickle, preserving its DGP metadata.

    Testing archives may opt into unresolved IV nodes. Infinite and nonpositive
    finite IVs remain invalid; callers must explicitly handle rows touched by a
    missing node before using them as numerical inputs.
    """
    required = {
        "times",
        "index_spot",
        "name_spot",
        "index_iv",
        "name_iv",
        "states",
        "taus",
        "moneyness",
        "metadata",
    }
    with np.load(file_path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                f"VGSI archive is missing fields: {', '.join(sorted(missing))}"
            )
        try:
            metadata = json.loads(str(archive["metadata"].item()))
            config = metadata["config"]
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(
                "metadata must be a scalar JSON object containing config"
            ) from error
        if not isinstance(config, dict):
            raise ValueError("metadata.config must be a mapping")
        index_spot = np.asarray(archive["index_spot"], dtype=float)
        name_spot = np.asarray(archive["name_spot"], dtype=float)
        index_iv = np.asarray(archive["index_iv"], dtype=float)
        name_iv = np.asarray(archive["name_iv"], dtype=float)
        if (
            index_spot.ndim != 1
            or name_spot.ndim != 2
            or name_spot.shape[1] != len(index_spot)
        ):
            raise ValueError("archive requires index_spot (T,) and name_spot (names,T)")
        if index_iv.ndim != 3 or name_iv.shape != (
            len(index_spot),
            name_spot.shape[0],
            *index_iv.shape[1:],
        ):
            raise ValueError(
                "archive requires index_iv (T,H,K) and name_iv (T,names,H,K)"
            )
        return VGSIPath(
            times=np.asarray(archive["times"], dtype=float),
            spots=np.column_stack((index_spot, name_spot.T)),
            iv=np.concatenate((index_iv[:, None], name_iv), axis=1),
            tenors=np.asarray(archive["taus"], dtype=float),
            lkft=np.asarray(archive["moneyness"], dtype=float),
            states=np.asarray(archive["states"], dtype=float),
            config=config,
            metadata=metadata,
            gaussian_iid=(
                np.asarray(archive["gaussian_iid"], dtype=float)
                if "gaussian_iid" in archive.files
                else None
            ),
            vg_clock_uniform=(
                np.asarray(archive["vg_clock_uniform"], dtype=float)
                if "vg_clock_uniform" in archive.files
                else None
            ),
            shared_nig_uniform=(
                np.asarray(archive["shared_nig_uniform"], dtype=float)
                if "shared_nig_uniform" in archive.files
                else None
            ),
            allow_missing_iv=allow_missing_iv,
        )


@dataclass(frozen=True)
class VGSISimulation:
    """One contiguous training/testing archive pair for a single simulation."""

    path_id: int
    training: VGSIPath
    testing: VGSIPath
    training_file: Path
    testing_file: Path


def load_vgsi_simulation(directory: str | Path, path_id: int) -> VGSISimulation:
    """Load and validate a paired ``training``/``testing`` simulation."""
    if (
        isinstance(path_id, bool)
        or not isinstance(path_id, (int, np.integer))
        or path_id < 0
    ):
        raise ValueError("path_id must be a nonnegative integer")
    root = Path(directory)
    training_file = root / "training" / f"path_{path_id:03d}.npz"
    testing_file = root / "testing" / f"path_{path_id:03d}.npz"
    missing = [
        str(path) for path in (training_file, testing_file) if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"requested paired VGSI paths are missing: {', '.join(missing)}"
        )
    training = load_vgsi_path(training_file)
    testing = load_vgsi_path(testing_file, allow_missing_iv=True)
    for label, path, expected_split in (
        ("training", training, "training"),
        ("testing", testing, "testing"),
    ):
        metadata = path.metadata
        if metadata.get("split") != expected_split:
            raise ValueError(
                f"{label} archive metadata.split must be {expected_split!r}"
            )
        if metadata.get("path_id") != path_id:
            raise ValueError(
                f"{label} archive metadata.path_id disagrees with its filename"
            )
        n_steps = metadata.get("n_steps")
        start_step = metadata.get("start_step")
        if (
            isinstance(n_steps, bool)
            or not isinstance(n_steps, int)
            or n_steps != len(path.times) - 1
            or path.config.get("n_steps") != n_steps
        ):
            raise ValueError(f"{label} archive n_steps disagrees with its arrays")
        if (
            isinstance(start_step, bool)
            or not isinstance(start_step, int)
            or start_step < 0
            or not np.isclose(
                path.times[0], start_step * path.dt, rtol=1e-9, atol=1e-12
            )
        ):
            raise ValueError(
                f"{label} archive start_step disagrees with its first time"
            )
    if training.metadata.get("path_seed") != testing.metadata.get("path_seed"):
        raise ValueError("paired archives must have the same path_seed")
    train_config = dict(training.config)
    test_config = dict(testing.config)
    train_config.pop("n_steps", None)
    test_config.pop("n_steps", None)
    if train_config != test_config:
        raise ValueError("paired archives must use the same DGP configuration")
    if (
        training.spots.shape[1:] != testing.spots.shape[1:]
        or training.iv.shape[1:] != testing.iv.shape[1:]
        or training.states.shape[1:] != testing.states.shape[1:]
        or not np.array_equal(training.tenors, testing.tenors)
        or not np.array_equal(training.lkft, testing.lkft)
    ):
        raise ValueError("paired archives must use identical asset and surface layouts")
    boundary_matches = (
        training.times[-1] == testing.times[0]
        and np.array_equal(training.spots[-1], testing.spots[0])
        and np.array_equal(training.states[-1], testing.states[0])
        and np.array_equal(training.iv[-1], testing.iv[0], equal_nan=True)
    )
    if not boundary_matches:
        raise ValueError(
            "training terminal and testing initial observations must match"
        )
    if not np.isfinite(testing.iv[-1]).all():
        raise ValueError("testing terminal IV surface must be finite for forecasting")
    expected_start = training.metadata.get("start_step", 0) + training.metadata.get(
        "n_steps", len(training.times) - 1
    )
    if testing.metadata.get("start_step") != expected_start:
        raise ValueError(
            "testing start_step must immediately follow the training split"
        )
    return VGSISimulation(path_id, training, testing, training_file, testing_file)


@dataclass(frozen=True)
class VGSIFeatures:
    """Forecast pairs, observable conditions, and raw forecast-date indices."""

    x: FloatArray
    c: FloatArray
    origins: NDArray[np.int64]


def _rv_windows(values: Sequence[int]) -> tuple[int, ...]:
    windows = tuple(values)
    if not windows or any(
        isinstance(window, bool)
        or not isinstance(window, (int, np.integer))
        or window < 2
        for window in windows
    ):
        raise ValueError(
            "rv_windows must contain integer windows of at least two trading days"
        )
    if len(set(windows)) != len(windows):
        raise ValueError("rv_windows must not contain duplicates")
    return windows


def bipower_condition(
    path: VGSIPath,
    origin: int,
    rv_windows: Sequence[int] = (5, 21, 63),
) -> FloatArray:
    """Return annualized bipower variances at one date, shaped ``(assets, windows)``."""
    return volatility_condition(
        path,
        origin,
        rv_windows,
        method="bipower_variation",
    )


def fit_spot_garch(path: VGSIPath) -> GARCH11:
    """Calibrate one GARCH(1,1) per asset by QMLE on every archived spot return.

    The constant mean is the sample mean. Gaussian QMLE is location/scale
    equivariant, so the parameters match a GARCH fitted to the standardized
    spot scores of the same archive, as used by the GARCH-FHS challenger.
    """
    return GARCH11.fit(np.diff(np.log(path.spots), axis=0))


def _volatility_conditions(
    path: VGSIPath,
    origins: NDArray[np.int64],
    windows: tuple[int, ...],
    method: str,
    ewma_decay: float,
    garch: GARCH11 | None = None,
) -> FloatArray:
    if method not in VOLATILITY_CONDITION_METHODS:
        choices = ", ".join(repr(value) for value in VOLATILITY_CONDITION_METHODS)
        raise ValueError(f"volatility condition method must be one of {choices}")

    returns = np.diff(np.log(path.spots), axis=0)
    if method == "garch_volatility":
        if not isinstance(garch, GARCH11) or garch.columns != returns.shape[1]:
            raise ValueError(
                "garch_volatility requires a fitted GARCH11 with one column per asset"
            )
        # Row t is the variance of returns[t] given returns before t, i.e. the
        # one-step-ahead forecast available at forecast origin t.
        variance = garch.filter(returns)
        return 0.5 * np.log(variance[origins] / path.dt)[..., None]

    if method == "bipower_variation":
        adjacent_products = np.abs(returns[1:]) * np.abs(returns[:-1])
        estimates = [
            (np.pi / (2 * path.dt))
            * np.lib.stride_tricks.sliding_window_view(
                adjacent_products, window - 1, axis=0
            ).mean(axis=-1)[origins - window]
            for window in windows
        ]
        return np.stack(estimates, axis=-1)

    if method == "realised_volatility":
        squared_returns = returns**2
        estimates = [
            np.sqrt(
                np.lib.stride_tricks.sliding_window_view(
                    squared_returns, window, axis=0
                ).mean(axis=-1)[origins - window]
                / path.dt
            )
            for window in windows
        ]
        return np.stack(estimates, axis=-1)

    if (
        isinstance(ewma_decay, bool)
        or not isinstance(ewma_decay, (int, float))
        or not np.isfinite(ewma_decay)
        or not 0 < ewma_decay < 1
    ):
        raise ValueError("ewma_decay must lie strictly between zero and one")
    variance = np.empty_like(returns)
    variance[0] = returns[0] ** 2
    for row in range(1, len(returns)):
        variance[row] = (
            ewma_decay * variance[row - 1] + (1 - ewma_decay) * returns[row] ** 2
        )
    return np.sqrt(variance[origins - 1] / path.dt)[..., None]


def volatility_condition(
    path: VGSIPath,
    origin: int,
    rv_windows: Sequence[int] = (5, 21, 63),
    *,
    method: str = "bipower_variation",
    ewma_decay: float = 0.94,
    garch: GARCH11 | None = None,
) -> FloatArray:
    """Return a causal spot-volatility condition at one forecast origin.

    Rolling bipower variation and realised volatility return one feature per
    configured window. EWMA volatility returns one feature and uses
    ``ewma_decay``. GARCH volatility returns one feature, the log annualized
    one-step-ahead conditional volatility from filtering the path's spot
    returns with the per-asset ``garch`` model started at its initial variance.
    All estimates are annualized; the bipower estimate remains a variance, the
    realised and EWMA estimates are volatilities and the GARCH estimate is a
    log-volatility.
    """
    windows = _rv_windows(rv_windows)
    if (
        isinstance(origin, bool)
        or not isinstance(origin, (int, np.integer))
        or origin < max(windows)
        or origin >= len(path.times)
    ):
        raise ValueError("origin must be a path date with enough volatility history")
    return _volatility_conditions(
        path,
        np.asarray([origin], dtype=np.int64),
        windows,
        method,
        ewma_decay,
        garch,
    )[0]


def terminal_condition(
    path: VGSIPath,
    rv_windows: Sequence[int] = (5, 21, 63),
    *,
    volatility_method: str = "bipower_variation",
    ewma_decay: float = 0.94,
    garch: GARCH11 | None = None,
) -> FloatArray:
    """Return terminal log-IV, selected volatility condition, and spot placeholder."""
    current_log_iv = np.log(path.iv[-1]).reshape(path.spots.shape[1], -1)
    volatility = volatility_condition(
        path,
        len(path.times) - 1,
        rv_windows,
        method=volatility_method,
        ewma_decay=ewma_decay,
        garch=garch,
    )
    return np.concatenate(
        (current_log_iv, volatility, np.zeros((*volatility.shape[:-1], 1))),
        axis=-1,
    )


def path_shocks(path: VGSIPath) -> FloatArray:
    """Return every adjacent log-IV/log-spot shock in an archive.

    Missing testing IV nodes propagate only to the affected transition rows, so
    a caller can remove those complete rows before updating a filtered model.
    """
    log_iv = np.log(path.iv).reshape(len(path.times), path.spots.shape[1], -1)
    return np.concatenate(
        (
            np.diff(log_iv, axis=0),
            np.diff(np.log(path.spots), axis=0)[..., None],
        ),
        axis=-1,
    )


def make_features(
    path: VGSIPath,
    rv_windows: Sequence[int] = (5, 21, 63),
    *,
    volatility_method: str = "bipower_variation",
    ewma_decay: float = 0.94,
    garch: GARCH11 | None = None,
) -> VGSIFeatures:
    """Pair next-day shocks with current log-IV and a causal volatility estimate.

    ``volatility_method`` selects rolling bipower variation, rolling realised
    volatility, causal EWMA volatility, or causal GARCH log-volatility using the
    fitted per-asset ``garch`` model. ``rv_windows`` determines the common
    warm-up and the rolling estimators' lookbacks. EWMA and GARCH emit a single
    condition feature regardless of the number of rolling windows.
    """
    windows = _rv_windows(rv_windows)
    origins = np.arange(max(windows), len(path.times) - 1, dtype=np.int64)
    if not origins.size:
        raise ValueError(
            "path is too short for the requested bipower-variation windows"
        )
    log_iv = np.log(path.iv).reshape(len(path.times), path.spots.shape[1], -1)
    returns = np.diff(np.log(path.spots), axis=0)
    volatility = _volatility_conditions(
        path, origins, windows, volatility_method, ewma_decay, garch
    )
    return VGSIFeatures(
        x=np.concatenate(
            (np.diff(log_iv, axis=0)[origins], returns[origins, :, None]), axis=-1
        ),
        c=np.concatenate((log_iv[origins], volatility), axis=-1),
        origins=origins,
    )


@dataclass(frozen=True)
class Standardizer:
    """Training-fitted moments with any leading sample dimensions and fixed trailing feature shape."""

    mean: FloatArray
    scale: FloatArray

    def __post_init__(self) -> None:
        if (
            self.mean.ndim < 1
            or self.mean.shape != self.scale.shape
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all()
            or np.any(self.scale <= 0)
        ):
            raise ValueError(
                "normalization moments must be finite, aligned and have positive scales"
            )

    @classmethod
    def fit(cls, values: ArrayLike) -> Standardizer:
        """Fit across the first (date) axis; constant features keep unit scale."""
        data = np.asarray(values, dtype=float)
        if data.ndim < 2 or len(data) < 2 or not np.isfinite(data).all():
            raise ValueError("normalization requires at least two finite observations")
        scale = data.std(axis=0)
        return cls(data.mean(axis=0), np.where(scale > 0, scale, 1.0))

    def _values(self, values: ArrayLike) -> FloatArray:
        data = np.asarray(values, dtype=float)
        if (
            data.shape[-self.mean.ndim :] != self.mean.shape
            or not np.isfinite(data).all()
        ):
            raise ValueError(
                "values must be finite and match the fitted trailing feature shape"
            )
        return data

    def transform(self, values: ArrayLike) -> FloatArray:
        """Apply training-fitted centering and scaling."""
        return (self._values(values) - self.mean) / self.scale

    def inverse(self, values: ArrayLike) -> FloatArray:
        """Undo centering and scaling, preserving leading dimensions."""
        return self._values(values) * self.scale + self.mean


@dataclass(frozen=True)
class VGSIData:
    """Date loaders (x1,x2,c1,c2,mask) and their training-only normalization."""

    loaders: dict[str, DataLoader]
    x_scaler: Standardizer
    c_scaler: Standardizer
    train_size: int
    validation_size: int


@dataclass(frozen=True)
class VGSICVAECascadeData:
    """CVAE loaders for index responses and pooled index-conditioned names."""

    index_loaders: dict[str, DataLoader]
    name_loaders: dict[str, DataLoader]


def make_cvae_cascade_loaders(
    data: VGSIData,
    batch_size: int = 64,
    seed: int = 0,
) -> VGSICVAECascadeData:
    """Derive CVAE loaders from chronologically split, normalized HVAE data.

    Index batches contain ``(x_index, c_index)``. Pooled-name batches contain
    ``(x_name, concat(c_name, x_index))``; the same date's observed index IV
    shock is broadcast to every active name before records are flattened.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    index_loaders: dict[str, DataLoader] = {}
    name_loaders: dict[str, DataLoader] = {}
    for split in ("train", "validation"):
        source = data.loaders.get(split)
        if source is None or not isinstance(source.dataset, TensorDataset):
            raise ValueError(f"{split} data must use a TensorDataset")
        tensors = source.dataset.tensors
        if len(tensors) != 5:
            raise ValueError(f"{split} data must contain x1, x2, c1, c2 and child_mask")
        x1, x2, c1, c2, child_mask = tensors
        if (
            x1.ndim != 2
            or x2.ndim != 3
            or c2.ndim != 3
            or child_mask.shape != x2.shape[:2]
            or c1.ndim != 2
            or x1.shape[0] != x2.shape[0]
            or c1.shape[0] != x1.shape[0]
            or c2.shape[:2] != x2.shape[:2]
            or c2.shape[2] != c1.shape[1]
            or x2.shape[1] == 0
            or x2.shape[2] != x1.shape[1]
        ):
            raise ValueError(f"{split} tensors have incompatible cascade shapes")

        index_for_names = x1[:, None, :].expand(-1, x2.shape[1], -1)
        augmented = torch.cat((c2, index_for_names), dim=-1)
        active = child_mask.bool()
        name_x = x2[active]
        name_c = augmented[active]
        if name_x.shape[0] == 0:
            raise ValueError(f"{split} data must contain active names")

        shuffle = split == "train"
        index_loaders[split] = DataLoader(
            TensorDataset(x1, c1),
            batch_size=batch_size,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed),
        )
        name_loaders[split] = DataLoader(
            TensorDataset(name_x, name_c),
            batch_size=batch_size,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed + 1),
        )
    return VGSICVAECascadeData(index_loaders, name_loaders)


def make_loaders(
    features: VGSIFeatures,
    train_size: int = 2000,
    validation_size: int = 400,
    batch_size: int = 64,
    seed: int = 0,
    *,
    observed_names: int | None = None,
) -> VGSIData:
    """Split by date and fit moments on training only.

    With ``observed_names``, exclude later names and pool child moments across
    fitted names, allowing normalization to transfer to an unseen name.
    """
    for label, value in (
        ("train_size", train_size),
        ("validation_size", validation_size),
        ("batch_size", batch_size),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{label} must be a positive integer")
    if train_size < 2 or train_size + validation_size > len(features.x):
        raise ValueError(
            "features must contain at least two training dates and the requested validation dates"
        )
    if (
        features.x.ndim != 3
        or features.c.ndim != 3
        or features.x.shape[:2] != features.c.shape[:2]
    ):
        raise ValueError(
            "x and c must have shape (dates, assets, features), with matching dates and assets"
        )
    if features.x.shape[1] < 2 or len(features.origins) != len(features.x):
        raise ValueError(
            "features require aligned origins, an index and at least one name"
        )
    if observed_names is not None:
        if (
            not isinstance(observed_names, int)
            or isinstance(observed_names, bool)
            or not 1 <= observed_names < features.x.shape[1]
        ):
            raise ValueError(
                "observed_names must select an available nonempty prefix of names"
            )
        features = VGSIFeatures(
            features.x[:, : observed_names + 1],
            features.c[:, : observed_names + 1],
            features.origins,
        )
    x_scaler, c_scaler = (
        Standardizer.fit(features.x[:train_size]),
        Standardizer.fit(features.c[:train_size]),
    )
    if observed_names is not None:

        def shared_scaler(values: FloatArray) -> Standardizer:
            parent = Standardizer.fit(values[:train_size, 0])
            children = Standardizer.fit(
                values[:train_size, 1:].reshape(-1, values.shape[-1])
            )
            return Standardizer(
                np.stack([parent.mean] + [children.mean] * observed_names),
                np.stack([parent.scale] + [children.scale] * observed_names),
            )

        x_scaler, c_scaler = shared_scaler(features.x), shared_scaler(features.c)
    loaders = {}
    for label, start, end in (
        ("train", 0, train_size),
        ("validation", train_size, train_size + validation_size),
    ):
        x = torch.as_tensor(
            x_scaler.transform(features.x[start:end]), dtype=torch.float32
        )
        c = torch.as_tensor(
            c_scaler.transform(features.c[start:end]), dtype=torch.float32
        )
        dataset = TensorDataset(
            x[:, 0],
            x[:, 1:],
            c[:, 0],
            c[:, 1:],
            torch.ones(x.shape[:2], dtype=torch.bool)[:, 1:],
        )
        loaders[label] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(label == "train"),
            generator=torch.Generator().manual_seed(seed),
        )
    return VGSIData(loaders, x_scaler, c_scaler, train_size, validation_size)

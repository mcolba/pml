"""Reproducible VGSI scenario experiments; scripts only select the experiment."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyro
import torch
import yaml
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
from tqdm import tqdm

from src.data.vgsi import (
    VOLATILITY_CONDITION_METHODS,
    VGSICVAECascadeData,
    VGSIData,
    VGSIFeatures,
    VGSIPath,
    fit_spot_garch,
    load_vgsi_simulation,
    make_cvae_cascade_loaders,
    make_features,
    make_loaders,
    path_shocks,
    terminal_condition,
)
from src.distribution_metrics import maximum_mean_discrepancy, sliced_wasserstein
from src.garch import GARCH11
from src.risk.arbitrage import (
    CONSTRAINT_FAMILIES,
    CohenArbitrageDiagnostics,
    cohen_surface_arbitrage_diagnostics,
)
from src.risk.challengers import (
    PCAHistoricalSimulation,
    quantile_map_marginals,
)
from src.risk.inference import bootstrap_path_means, model_confidence_set
from src.risk.portfolio import (
    Portfolio,
    delta_hedged_atm_straddle,
    normalize_gross_vega01,
    surface_portfolio_values,
    vega_matched_risk_reversal,
    vega_matched_straddle_calendar,
    vega_matched_straddle_spread,
    vega_matched_volatility_butterfly,
)
from src.risk.value_at_risk import (
    conditional_coverage_bias,
    conditional_coverage_rmse,
    exceedance_rate,
    log_var_bias,
    log_var_rmse,
    portfolio_pnl,
    quantile_loss,
    relative_excess_quantile_loss,
    scenario_surfaces,
    value_at_risk,
)
from src.risk.vgsi_innovation_transport import (
    transport_vgsi_continuation,
    transport_vgsi_spot_scenarios,
)
from src.vae.cvae import IndexNameCVAECascade
from src.vae.hvae import HierarchicalVAE
from src.vae.training import LinearBetaAnnealing, PatienceStopping, TrainingConfig
from src.vae.utils.nn import MeanPoolSetEncoder

log = logging.getLogger(__name__)
DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "scripts/sc_gen_experiments/config.yaml"
)
ARBITRAGE_TOLERANCE = 1e-10
NORMALIZED_SPOT = 100.0
SCENARIO_PROTOCOL = "deterministic_joint_test_history_v8_control_var_measures"
NEURAL_METHODS = ("HVAE", "CVAE_HIST")
FHS_METHODS = ("ewma", "garch")


def configure_logging() -> None:
    """Show concise experiment and training progress, including in notebooks."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    # Notebook hosts may already own the root handler and its logging level.
    log.setLevel(logging.INFO)
    logging.getLogger("src.vae.training").setLevel(logging.INFO)
    for library in ("jax", "vol_risk"):
        logging.getLogger(library).setLevel(logging.WARNING)


def load_config(
    file_path: str | Path = DEFAULT_CONFIG, *, smoke: bool = False
) -> dict[str, Any]:
    """Load YAML; resolve paths relative to it and optionally reduce pipeline-check work."""
    source = Path(file_path).resolve()
    with source.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    sections = {
        "hvae": "z1_dim z2_dim hidden_dim learning_rate max_epochs patience beta_start beta_target annealing_epochs validation_beta volatility_condition",
        "challengers": "fhs_method ewma_decay pca",
        "sampling": "model_samples oracle_samples density_samples projections pricing_chunk_size",
        "portfolio": "type tenor calendar_short_tenor calendar_tenor wing_lkft vega_basis bounds",
    }
    _check_keys(
        config,
        "data_directory data_run_id output_directory calibration_run var_spot_law "
        "independent_dgp_spot_law include_cvae include_control path_ids seed "
        "validation_fraction rv_windows "
        "forecast_count forecast_stride batch_size device confidence "
        + " ".join(sections),
    )
    for section, keys in sections.items():
        _check_keys(config[section], keys)
    _check_keys(config["challengers"]["pca"], "n_components")
    for key in ("data_run_id", "calibration_run"):
        value = config[key]
        path = Path(value) if isinstance(value, str) else None
        if (
            path is None
            or not value
            or value != value.strip()
            or value in {".", ".."}
            or path.is_absolute()
            or bool(path.drive)
            or path.parts != (value,)
        ):
            raise ValueError(f"{key} must be a nonempty single directory name")
    for key in ("data_directory", "output_directory"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"{key} must be a nonempty path string")
        path = source.parent / config[key]
        if key == "data_directory":
            path /= config["data_run_id"]
        config[key] = str(path.resolve())
    spot_law = config["var_spot_law"]
    if not isinstance(spot_law, str) or spot_law not in {
        "fhs",
        "fhs_ot",
        "vgsi_innovation_transport",
    }:
        raise ValueError(
            "var_spot_law must be 'fhs', 'fhs_ot' or "
            "'vgsi_innovation_transport'"
        )
    independent_dgp_spot_law = config["independent_dgp_spot_law"]
    if not isinstance(independent_dgp_spot_law, bool):
        raise ValueError("independent_dgp_spot_law must be true or false")
    if not isinstance(config["include_cvae"], bool):
        raise ValueError("include_cvae must be true or false")
    if not isinstance(config["include_control"], bool):
        raise ValueError("include_control must be true or false")
    if not independent_dgp_spot_law and spot_law != "vgsi_innovation_transport":
        raise ValueError(
            "independent_dgp_spot_law=false requires "
            "var_spot_law='vgsi_innovation_transport' so the DGP state can be "
            "conditioned coherently on the selected spot rows"
        )
    if smoke:
        config = copy.deepcopy(config)
        config.update(forecast_count=1)
        config["path_ids"] = [0]
        config["output_directory"] = str(Path(config["output_directory"]) / "smoke")
        config["hvae"].update(
            hidden_dim=[16], max_epochs=2, patience=2, annealing_epochs=0
        )
        config["sampling"].update(
            model_samples=8, oracle_samples=8, density_samples=8, projections=8
        )
    config["_pair_limit"] = 160 if smoke else None
    for key in ("forecast_count", "forecast_stride", "batch_size"):
        _positive_integer(config[key], key)
    if config["forecast_count"] != 1 or config["forecast_stride"] != 1:
        raise ValueError(
            "paired-split experiments require one terminal forecast per simulation"
        )
    if (
        isinstance(config["seed"], bool)
        or not isinstance(config["seed"], int)
        or config["seed"] < 0
    ):
        raise ValueError("seed must be a nonnegative integer")
    validation_fraction = config["validation_fraction"]
    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not np.isfinite(validation_fraction)
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must lie strictly between zero and one")
    windows = config["rv_windows"]
    if not windows or any(
        isinstance(w, bool) or not isinstance(w, int) or w < 2 for w in windows
    ):
        raise ValueError("rv_windows must contain integer windows >= 2")
    if len(set(windows)) != len(windows):
        raise ValueError("rv_windows must not contain duplicates")
    for key, value in config["sampling"].items():
        _positive_integer(value, key)
    if config["sampling"]["density_samples"] > config["sampling"]["oracle_samples"]:
        raise ValueError("density_samples must not exceed oracle_samples")
    if not independent_dgp_spot_law and len(
        {
            config["sampling"]["model_samples"],
            config["sampling"]["oracle_samples"],
            config["sampling"]["density_samples"],
        }
    ) != 1:
        raise ValueError(
            "common transported-spot mode requires model_samples, oracle_samples "
            "and density_samples to be equal"
        )
    levels = np.asarray(config["confidence"], dtype=float)
    if levels.ndim != 1 or not len(levels) or not np.all((levels > 0) & (levels < 1)):
        raise ValueError(
            "confidence must contain probabilities strictly between zero and one"
        )
    if config["portfolio"]["type"] != "surface_risk_suite":
        raise ValueError(
            "unsupported portfolio type; add its builder in build_portfolios"
        )
    portfolio = config["portfolio"]
    if (
        not isinstance(portfolio["vega_basis"], str)
        or portfolio["vega_basis"] not in {"absolute", "relative"}
    ):
        raise ValueError(
            "portfolio.vega_basis must be 'absolute' or 'relative'"
        )
    tenors = (
        portfolio["tenor"],
        portfolio["calendar_short_tenor"],
        portfolio["calendar_tenor"],
    )
    if any(
        isinstance(tenor, bool)
        or not isinstance(tenor, (int, float))
        or not np.isfinite(tenor)
        or tenor <= 0
        for tenor in tenors
    ) or portfolio["bounds"] not in {"flat", "raise"}:
        raise ValueError(
            "portfolio requires positive tenors and bounds='flat' or 'raise'"
        )
    if portfolio["calendar_tenor"] <= portfolio["calendar_short_tenor"]:
        raise ValueError(
            "portfolio.calendar_tenor must exceed portfolio.calendar_short_tenor"
        )
    wing_lkft = portfolio["wing_lkft"]
    if (
        isinstance(wing_lkft, bool)
        or not isinstance(wing_lkft, (int, float))
        or not np.isfinite(wing_lkft)
        or wing_lkft <= 0
    ):
        raise ValueError("portfolio.wing_lkft must be finite and positive")
    model = config["hvae"]
    if model["volatility_condition"] not in VOLATILITY_CONDITION_METHODS:
        choices = ", ".join(repr(value) for value in VOLATILITY_CONDITION_METHODS)
        raise ValueError(f"hvae.volatility_condition must be one of {choices}")
    for key in ("z1_dim", "z2_dim", "max_epochs", "patience"):
        _positive_integer(model[key], key)
    widths = model["hidden_dim"]
    if not isinstance(widths, list) or not widths:
        raise ValueError("hidden_dim must be a nonempty list of layer widths")
    for width in widths:
        _positive_integer(width, "hidden_dim width")
    annealing = model["annealing_epochs"]
    if (
        isinstance(annealing, bool)
        or not isinstance(annealing, int)
        or not 0 <= annealing <= model["max_epochs"]
    ):
        raise ValueError(
            "annealing_epochs must be an integer between zero and max_epochs"
        )
    if not np.isfinite(model["learning_rate"]) or model["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive")
    for key in ("beta_start", "beta_target", "validation_beta"):
        value = model[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value < 0
            or (key != "beta_start" and value == 0)
        ):
            bound = "nonnegative" if key == "beta_start" else "positive"
            raise ValueError(f"{key} must be finite and {bound}")
    challengers = config["challengers"]
    _positive_integer(challengers["pca"]["n_components"], "n_components")
    if challengers["fhs_method"] not in FHS_METHODS:
        choices = ", ".join(repr(value) for value in FHS_METHODS)
        raise ValueError(f"challengers.fhs_method must be one of {choices}")
    decay = challengers["ewma_decay"]
    if (
        isinstance(decay, bool)
        or not isinstance(decay, (int, float))
        or not np.isfinite(decay)
        or not 0 < decay < 1
    ):
        raise ValueError(
            "challengers.ewma_decay must lie strictly between zero and one"
        )
    torch.device(config["device"])
    ids = config["path_ids"]
    if ids is not None and (
        not isinstance(ids, list)
        or not ids
        or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(
            "path_ids must be null or a nonempty list of distinct nonnegative integers"
        )
    return config


def _enabled_neural_methods(config: dict[str, Any]) -> tuple[str, ...]:
    """Return neural scenario methods enabled by the experiment configuration."""
    if config["include_cvae"]:
        return NEURAL_METHODS
    return ("HVAE",)


def _enabled_var_methods(
    config: dict[str, Any],
    neural_methods: Sequence[str],
    challenger_methods: Sequence[str],
) -> tuple[str, ...]:
    """Return estimated and optional DGP-control methods used for VaR."""
    methods = (*neural_methods, *challenger_methods)
    return ("CONTROL", *methods) if config["include_control"] else methods


def _positive_integer(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def _chronological_split_sizes(
    available_pairs: int,
    validation_fraction: float,
    pair_limit: int | None = None,
) -> tuple[int, int]:
    """Return train/validation counts for an ordered percentage split."""
    pair_count = (
        available_pairs if pair_limit is None else min(available_pairs, pair_limit)
    )
    validation_size = int(np.ceil(pair_count * validation_fraction))
    train_size = pair_count - validation_size
    if train_size < 2:
        raise ValueError(
            "validation_fraction leaves fewer than two usable training pairs"
        )
    return train_size, validation_size


def _check_keys(mapping: Any, keys: str) -> None:
    expected = set(keys.split())
    if not isinstance(mapping, dict) or set(mapping) != expected:
        raise ValueError(
            f"configuration requires exactly these keys: {', '.join(sorted(expected))}"
        )


def build_portfolios(
    path: VGSIPath,
    origin: int,
    settings: dict[str, Any],
    *,
    current_iv: np.ndarray | None = None,
) -> list[Portfolio]:
    """Build spot-100 portfolios with unit gross vega01 at the actual IV state."""
    if settings["type"] != "surface_risk_suite":
        raise ValueError(f"unsupported portfolio type: {settings['type']}")
    surfaces = observable_current_iv(path, origin) if current_iv is None else current_iv
    n_assets = path.spots.shape[1]
    spots = np.full(n_assets, NORMALIZED_SPOT)
    hidden_asset = n_assets - 1
    sibling_asset = hidden_asset - 1
    time = float(path.times[origin])
    dividends = _dividends(path)
    shared = dict(
        time=time,
        rate=path.config["r"],
        dividends=dividends,
        bounds=settings["bounds"],
    )
    matched = dict(shared, vega_basis=settings["vega_basis"])
    portfolios = [
        (
            delta_hedged_atm_straddle(
                spots,
                surfaces,
                path.tenors,
                path.lkft,
                tenor=settings["tenor"],
                asset=hidden_asset,
                **shared,
            ),
            f"delta_hedged_atm_straddle_sn_{hidden_asset}",
        ),
        (
            vega_matched_risk_reversal(
                spots,
                surfaces,
                path.tenors,
                path.lkft,
                tenor=settings["tenor"],
                asset=hidden_asset,
                wing_lkft=settings["wing_lkft"],
                **matched,
            ),
            f"vega_matched_risk_reversal_sn_{hidden_asset}",
        ),
        (
            vega_matched_volatility_butterfly(
                spots,
                surfaces,
                path.tenors,
                path.lkft,
                tenor=settings["tenor"],
                asset=hidden_asset,
                wing_lkft=settings["wing_lkft"],
                **matched,
            ),
            f"vega_matched_volatility_butterfly_sn_{hidden_asset}",
        ),
        (
            vega_matched_straddle_calendar(
                spots,
                surfaces,
                path.tenors,
                path.lkft,
                short_tenor=settings["calendar_short_tenor"],
                long_tenor=settings["calendar_tenor"],
                asset=hidden_asset,
                **matched,
            ),
            f"vega_matched_straddle_calendar_sn_{hidden_asset}",
        ),
        (
            vega_matched_straddle_spread(
                spots,
                surfaces,
                path.tenors,
                path.lkft,
                tenor=settings["tenor"],
                long_asset=hidden_asset,
                short_asset=0,
                **matched,
            ),
            f"vega_matched_straddle_sn_{hidden_asset}_vs_index",
        ),
        (
            vega_matched_straddle_spread(
                spots,
                surfaces,
                path.tenors,
                path.lkft,
                tenor=settings["tenor"],
                long_asset=hidden_asset,
                short_asset=sibling_asset,
                **matched,
            ),
            f"vega_matched_straddle_sn_{hidden_asset}_vs_sn_{sibling_asset}",
        ),
    ]
    named = [
        Portfolio(portfolio.options, portfolio.spot_units, name)
        for portfolio, name in portfolios
    ]
    return [
        normalize_gross_vega01(
            portfolio,
            spots,
            surfaces,
            path.tenors,
            path.lkft,
            time=time,
            rate=path.config["r"],
            dividends=dividends,
            bounds=settings["bounds"],
        )
        for portfolio in named
    ]


def _dividends(path: VGSIPath) -> np.ndarray:
    return np.r_[
        path.config["q_idx"], np.repeat(path.config["q_sn"], path.spots.shape[1] - 1)
    ]


def observable_current_iv(path: VGSIPath, origin: int) -> np.ndarray:
    """Return a defensive copy of the fully observable terminal IV surface."""
    return path.iv[origin].copy()


def oracle_continuation(path: VGSIPath, origin: int, count: int, seed: int) -> Any:
    """Draw physical-measure one-day outcomes from the archived full DGP state."""
    from vol_risk.vol_sim.vgsi_market import simulate_continuation

    return simulate_continuation(
        path.engine_config(),
        path.snapshot(origin),
        n_scenarios=count,
        seed=seed,
        with_surfaces=False,
    )


def oracle_surface_scenarios(
    path: VGSIPath, continuation: Any, count: int, chunk_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return true-DGP absolute spots and IV nodes for a scenario subset."""
    from vol_risk.vol_sim.vgsi_surfaces import price_surface_batch

    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or not 0 < count <= len(continuation.states)
    ):
        raise ValueError(
            "count must select a nonempty subset of continuation scenarios"
        )
    surfaces = price_surface_batch(
        path.engine_config(), continuation.states[:count], chunk_size=chunk_size
    )
    iv = np.concatenate((surfaces.index_iv[:, None], surfaces.name_iv), axis=1)
    spots = np.column_stack(
        (continuation.index_spot[:count], continuation.name_spot[:count])
    )
    if not np.isfinite(iv).all() or np.any(iv <= 0):
        raise FloatingPointError(
            "DGP produced unresolved IV nodes; inspect its pricing configuration"
        )
    return spots, iv


def oracle_shocks(
    path: VGSIPath, origin: int, continuation: Any, count: int, chunk_size: int
) -> np.ndarray:
    """Return true-DGP log-IV changes and spot returns on the native grid."""
    spots, iv = oracle_surface_scenarios(path, continuation, count, chunk_size)
    changes = (np.log(iv) - np.log(path.iv[origin])).reshape(len(iv), len(spots[0]), -1)
    return np.concatenate(
        (changes, np.log(spots / path.spots[origin])[..., None]), axis=-1
    )


def _control_shocks(
    path: VGSIPath,
    origin: int,
    scenario_ids: np.ndarray,
    count: int,
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Draw CONTROL shocks and return their independently seeded provenance."""
    if config["independent_dgp_spot_law"]:
        continuation = oracle_continuation(path, origin, count, seed)
        spot_source = "direct_dgp_continuation"
    else:
        continuation = transport_vgsi_continuation(
            path,
            origin=origin,
            scenario_ids=scenario_ids,
            state_seed=seed,
        )
        spot_source = config["var_spot_law"]
    values = oracle_shocks(
        path,
        origin,
        continuation,
        count,
        config["sampling"]["pricing_chunk_size"],
    )
    spot_returns = np.column_stack(
        (continuation.index_log_return, continuation.name_log_return)
    )
    return values, {
        "control_seed": seed,
        "control_spot_source": spot_source,
        "control_spot_sha256": _array_sha256(spot_returns),
        "control_scenario_count": count,
    }


def oracle_portfolio_values(
    path: VGSIPath, continuation: Any, portfolio: Portfolio, chunk_size: int
) -> np.ndarray:
    """Direct Q repricing at one-day physical outcomes, with fixed strikes and holdings."""
    from vol_risk.risk_engine._protocols import Portfolio as DGPPortfolio
    from vol_risk.risk_engine._protocols import Position
    from vol_risk.risk_engine.valuation import VGSISpot, VGSIVanillaOption, step_pricer

    positions = [
        Position(
            VGSIVanillaOption(leg.asset, leg.strike, leg.expiry, leg.is_call),
            leg.quantity,
        )
        for leg in portfolio.options
    ]
    positions.extend(
        Position(VGSISpot(asset), float(units))
        for asset, units in enumerate(portfolio.spot_units)
        if units
    )
    return step_pricer(
        path.engine_config(),
        continuation,
        DGPPortfolio(positions),
        chunk_size=chunk_size,
    ).portfolio_values


def oracle_initial_value(
    path: VGSIPath, origin: int, portfolio: Portfolio, chunk_size: int
) -> float:
    """Mark today's fixed portfolio with the same direct pricer used at the horizon."""
    from vol_risk.vol_sim.vgsi_market import ContinuationResult

    snapshot = path.snapshot(origin)
    if snapshot.time < path.dt:
        raise ValueError(
            "direct initial marking requires at least one day of prior history"
        )
    # The pricer takes a one-step carrier; its destination here is today's state.
    carrier = ContinuationResult(
        path.engine_config(),
        replace(snapshot, time=snapshot.time - path.dt),
        path.spots[origin : origin + 1, 0],
        path.spots[origin : origin + 1, 1:],
        path.states[origin : origin + 1],
        seed=None,
    )
    return float(oracle_portfolio_values(path, carrier, portfolio, chunk_size)[0])


def _fit_model(
    path_file: Path,
    features: VGSIFeatures,
    data: VGSIData,
    config: dict[str, Any],
    output: Path,
    seed: int,
    retrain: bool,
) -> HierarchicalVAE:
    settings = config["hvae"]
    pyro.set_rng_seed(seed)
    model = HierarchicalVAE(
        x1_dim=features.x.shape[-1],
        x2_dim=features.x.shape[-1],
        c1_dim=features.c.shape[-1],
        c2_dim=features.c.shape[-1],
        z1_dim=settings["z1_dim"],
        z2_dim=settings["z2_dim"],
        hidden_dim=settings["hidden_dim"],
        set_encoder=MeanPoolSetEncoder(features.x.shape[-1] + features.c.shape[-1], 32),
    ).to(config["device"])
    with path_file.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
    checkpoint = output / f"{path_file.stem}.pt"
    if checkpoint.exists() and not retrain:
        saved = torch.load(checkpoint, map_location=config["device"], weights_only=True)
        if saved["data_sha256"] != fingerprint:
            raise ValueError(
                f"data changed since checkpoint {checkpoint}; rerun with --retrain"
            )
        model.load_state_dict(saved["state_dict"])
        log.info(
            "Reusing HVAE checkpoint %s; training skipped (use --retrain to refit)",
            checkpoint,
        )
    else:
        log.info(
            "Calibrating HVAE: z1=%d, z2=%d, hidden=%s, Adam lr=%g, "
            "max_epochs=%d, patience=%d, beta=%g -> %g over %d epochs, "
            "validation beta=%g, device=%s, seed=%d",
            settings["z1_dim"],
            settings["z2_dim"],
            settings["hidden_dim"],
            settings["learning_rate"],
            settings["max_epochs"],
            settings["patience"],
            settings["beta_start"],
            settings["beta_target"],
            settings["annealing_epochs"],
            settings["validation_beta"],
            config["device"],
            seed,
        )
        training = _vae_training_config(settings, seed)
        status, history = model.fit(
            data.loaders["train"], data.loaders["validation"], config=training
        )
        torch.save(
            {"state_dict": model.state_dict(), "data_sha256": fingerprint}, checkpoint
        )
        pd.DataFrame([asdict(row) for row in history]).to_csv(
            output / f"{path_file.stem}_training.csv", index=False
        )
        best = min(
            (row for row in history if row.epoch >= settings["annealing_epochs"]),
            key=lambda row: row.validation_objective,
        )
        log.info(
            "HVAE %s: %s after %d epochs (%.1fs); restored epoch %d, "
            "validation loss=%.3f; saved checkpoint and per-epoch training CSV",
            path_file.stem,
            status.name,
            len(history),
            history[-1].elapsed_seconds,
            best.epoch,
            best.validation_objective,
        )
    model.eval()
    return model


def _vae_training_config(settings: dict[str, Any], seed: int) -> TrainingConfig:
    """Build the common neural-scenario training protocol."""
    return TrainingConfig(
        stop_rule=PatienceStopping(
            patience=settings["patience"], max_epochs=settings["max_epochs"]
        ),
        beta_schedule=LinearBetaAnnealing(
            start=settings["beta_start"],
            target=settings["beta_target"],
            epochs=settings["annealing_epochs"],
        ),
        validation_beta=settings["validation_beta"],
        learning_rate=settings["learning_rate"],
        seed=seed,
        log_every=50,
    )


def _fit_cvae_cascade(
    path_file: Path,
    features: VGSIFeatures,
    data: VGSICVAECascadeData,
    config: dict[str, Any],
    output: Path,
    seed: int,
    retrain: bool,
) -> IndexNameCVAECascade:
    """Fit or restore the index-first, pooled-name CVAE challenger."""
    settings = config["hvae"]
    initialization_seed = _seed(seed, 11)
    pyro.set_rng_seed(initialization_seed)
    model = IndexNameCVAECascade(
        x_dim=features.x.shape[-1],
        c_dim=features.c.shape[-1],
        index_z_dim=settings["z1_dim"],
        name_z_dim=settings["z2_dim"],
        hidden_dim=settings["hidden_dim"],
    ).to(config["device"])
    with path_file.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
    checkpoint = output / f"{path_file.stem}_cvae_cascade.pt"
    if checkpoint.exists() and not retrain:
        saved = torch.load(checkpoint, map_location=config["device"], weights_only=True)
        if saved["data_sha256"] != fingerprint:
            raise ValueError(
                f"data changed since checkpoint {checkpoint}; rerun with --retrain"
            )
        model.load_state_dict(saved["state_dict"])
        log.info(
            "Reusing CVAE cascade checkpoint %s; training skipped "
            "(use --retrain to refit)",
            checkpoint,
        )
    else:
        log.info(
            "Calibrating CVAE cascade: index z=%d, name z=%d, hidden=%s, "
            "Adam lr=%g, max_epochs=%d, patience=%d, device=%s, seed=%d",
            settings["z1_dim"],
            settings["z2_dim"],
            settings["hidden_dim"],
            settings["learning_rate"],
            settings["max_epochs"],
            settings["patience"],
            config["device"],
            initialization_seed,
        )
        components = (
            ("index", model.index, data.index_loaders, _seed(seed, 12)),
            ("name", model.name, data.name_loaders, _seed(seed, 13)),
        )
        for label, component, loaders, component_seed in components:
            status, history = component.fit(
                loaders["train"],
                loaders["validation"],
                config=_vae_training_config(settings, component_seed),
            )
            pd.DataFrame([asdict(row) for row in history]).to_csv(
                output / f"{path_file.stem}_cvae_{label}_training.csv",
                index=False,
            )
            best = min(
                (row for row in history if row.epoch >= settings["annealing_epochs"]),
                key=lambda row: row.validation_objective,
            )
            log.info(
                "CVAE cascade %s %s: %s after %d epochs (%.1fs); restored "
                "epoch %d, validation loss=%.3f",
                path_file.stem,
                label,
                status.name,
                len(history),
                history[-1].elapsed_seconds,
                best.epoch,
                best.validation_objective,
            )
        torch.save(
            {"state_dict": model.state_dict(), "data_sha256": fingerprint},
            checkpoint,
        )
    model.eval()
    return model


def _model_shocks(
    model: HierarchicalVAE,
    data: VGSIData,
    condition: np.ndarray,
    count: int,
    seed: int,
    spot_shocks: np.ndarray,
) -> np.ndarray:
    """Generate IV shocks conditional on the supplied spot-return rows.

    Child moments are shared across the fitted names and transferred to the
    always-masked final name. Its observable current IV surface enters the
    forecast condition; its IV-change targets remain excluded from fitting,
    validation and response normalization.
    """
    if spot_shocks.shape != (count, condition.shape[0]):
        raise ValueError("spot_shocks must have shape (count, assets)")
    parameter = next(model.parameters())
    mean = np.concatenate((data.c_scaler.mean, data.c_scaler.mean[-1:]), axis=0)
    scale = np.concatenate((data.c_scaler.scale, data.c_scaler.scale[-1:]), axis=0)
    conditions = np.broadcast_to(condition, (count,) + condition.shape).copy()
    conditions[..., -1] = spot_shocks
    c = torch.as_tensor(
        (conditions - mean) / scale, dtype=parameter.dtype, device=parameter.device
    )
    with torch.no_grad():
        index, names = model.sample_joint(c[:, 0], c[:, 1:], 1, seed=seed)
    normalized = torch.cat((index.unsqueeze(2), names), dim=2)[:, 0].cpu().numpy()
    x_mean = np.concatenate((data.x_scaler.mean, data.x_scaler.mean[-1:]), axis=0)
    x_scale = np.concatenate((data.x_scaler.scale, data.x_scaler.scale[-1:]), axis=0)
    iv = normalized * x_scale + x_mean
    return np.concatenate((iv, spot_shocks[..., None]), axis=-1)


def _cvae_cascade_shocks(
    model: IndexNameCVAECascade,
    data: VGSIData,
    condition: np.ndarray,
    count: int,
    seed: int,
    spot_shocks: np.ndarray,
) -> np.ndarray:
    """Generate names from the exact sampled index IV scenario in each row."""
    if spot_shocks.shape != (count, condition.shape[0]):
        raise ValueError("spot_shocks must have shape (count, assets)")
    parameter = next(model.parameters())
    c_mean = np.concatenate((data.c_scaler.mean, data.c_scaler.mean[-1:]), axis=0)
    c_scale = np.concatenate(
        (data.c_scaler.scale, data.c_scaler.scale[-1:]), axis=0
    )
    conditions = np.broadcast_to(condition, (count,) + condition.shape).copy()
    conditions[..., -1] = spot_shocks
    normalized_conditions = torch.as_tensor(
        (conditions - c_mean) / c_scale,
        dtype=parameter.dtype,
        device=parameter.device,
    )
    with torch.no_grad():
        index, names = model.sample(
            normalized_conditions[:, 0],
            normalized_conditions[:, 1:],
            1,
            seed=seed,
        )
    normalized = torch.cat((index.unsqueeze(2), names), dim=2)[:, 0].cpu().numpy()
    x_mean = np.concatenate((data.x_scaler.mean, data.x_scaler.mean[-1:]), axis=0)
    x_scale = np.concatenate((data.x_scaler.scale, data.x_scaler.scale[-1:]), axis=0)
    iv = normalized * x_scale + x_mean
    return np.concatenate((iv, spot_shocks[..., None]), axis=-1)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _files_sha256(paths: Sequence[Path]) -> str:
    """Hash an ordered collection of named files for cache invalidation."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    """Hash an array's dtype, shape, and contiguous bytes."""
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _correlation_matrix_rmse(
    source: np.ndarray, target: np.ndarray, *, rank: bool = False
) -> float:
    """Return off-diagonal correlation RMSE, optionally on marginal ranks."""
    left = np.asarray(source, dtype=float)
    right = np.asarray(target, dtype=float)
    if (
        left.ndim != 2
        or left.shape != right.shape
        or left.shape[0] < 2
        or left.shape[1] < 2
        or not np.isfinite(left).all()
        or not np.isfinite(right).all()
    ):
        raise ValueError(
            "correlation diagnostics require matching finite (rows, assets) arrays"
        )
    if rank:
        left = np.apply_along_axis(rankdata, 0, left)
        right = np.apply_along_axis(rankdata, 0, right)
    left_correlation = np.corrcoef(left, rowvar=False)
    right_correlation = np.corrcoef(right, rowvar=False)
    upper = np.triu_indices(left.shape[1], k=1)
    differences = left_correlation[upper] - right_correlation[upper]
    finite = np.isfinite(differences)
    return (
        float(np.sqrt(np.mean(differences[finite] ** 2)))
        if np.any(finite)
        else float("nan")
    )


def _historical_scenario_indices(available: int, *, requested: int) -> np.ndarray:
    """Return a deterministic subset of the requested distinct history rows."""
    if (
        isinstance(available, bool)
        or not isinstance(available, int)
        or available < 1
    ):
        raise ValueError("historical scenario history must be a positive integer")
    if (
        isinstance(requested, bool)
        or not isinstance(requested, int)
        or requested < 1
    ):
        raise ValueError("requested historical scenario count must be a positive integer")
    if requested > available:
        raise ValueError(
            f"sampling.model_samples={requested} requires at least {requested} "
            f"distinct testing scenarios; found {available}. Regenerate the archive "
            "or lower all common-mode sampling budgets consistently."
        )
    if requested == available:
        return np.arange(available, dtype=np.int64)
    indices = np.rint(np.linspace(0, available - 1, requested)).astype(np.int64)
    if len(np.unique(indices)) != requested:
        raise RuntimeError("deterministic historical scenario indices must be distinct")
    return indices


def _volatility_settings(
    config: dict[str, Any], training_path: VGSIPath
) -> dict[str, Any]:
    """Return HVAE volatility-condition keywords shared with the FHS challenger.

    EWMA conditions use the challenger decay. GARCH conditions use a per-asset
    GARCH(1,1) calibrated by QMLE on every spot return of the training archive,
    the same sample and model as the GARCH-FHS spot columns.
    """
    method = config["hvae"]["volatility_condition"]
    return {
        "volatility_method": method,
        "ewma_decay": config["challengers"]["ewma_decay"],
        "garch": (
            fit_spot_garch(training_path) if method == "garch_volatility" else None
        ),
    }


def _fhs_options(config: dict[str, Any]) -> dict[str, Any]:
    """Return :class:`PCAHistoricalSimulation` keywords for the configured FHS."""
    challengers = config["challengers"]
    if challengers["fhs_method"] == "garch":
        return {"garch": True}
    return {"decay": challengers["ewma_decay"]}


def _experiment_features(
    path: VGSIPath,
    rv_windows: Sequence[int],
    volatility_method: str = "bipower_variation",
    ewma_decay: float = 0.94,
    garch: GARCH11 | None = None,
) -> tuple[VGSIFeatures, VGSIFeatures]:
    """Return full shocks and the IV-change target with observable conditions."""
    if volatility_method == "bipower_variation" and ewma_decay == 0.94 and garch is None:
        raw = make_features(path, rv_windows)
    else:
        raw = make_features(
            path,
            rv_windows,
            volatility_method=volatility_method,
            ewma_decay=ewma_decay,
            garch=garch,
        )
    features = VGSIFeatures(
        raw.x[..., :-1],
        np.concatenate((raw.c, raw.x[..., -1:]), axis=-1),
        raw.origins,
    )
    return raw, features


def _proxy_hidden_iv(shocks: np.ndarray, proxy_asset: int) -> np.ndarray:
    """Replace only the final name's IV returns; its observed spot return remains."""
    values = np.array(shocks, dtype=float, copy=True)
    hidden_asset = values.shape[1] - 1
    values[:, hidden_asset, :-1] = values[:, proxy_asset, :-1]
    return values


def _validate_historical_shocks(
    values: np.ndarray, *, label: str, proxy: str
) -> None:
    """Fail when observable spots or any post-proxy IV shock is unresolved."""
    if np.any(~np.isfinite(values[..., -1])):
        raise ValueError(f"observable {label} spot returns must be finite for {proxy}")
    if np.any(~np.isfinite(values[..., :-1])):
        raise ValueError(
            f"{label} contains unresolved non-proxy IV shocks for {proxy}"
        )


@dataclass(frozen=True)
class RunLayout:
    """Subfolders of one run; ``config.json`` and provenance stay at ``root``."""

    root: Path

    @property
    def training(self) -> Path:
        """Model checkpoints and per-epoch training histories."""
        return self.root / "training"

    @property
    def figures(self) -> Path:
        """PNG/PDF figures."""
        return self.root / "figures"

    @property
    def data(self) -> Path:
        """Result and summary CSV files."""
        return self.root / "data"

    @property
    def tables(self) -> Path:
        """LaTeX tables."""
        return self.root / "tables"

    def create(self) -> RunLayout:
        """Create any missing subfolder and return ``self``."""
        for directory in (self.training, self.figures, self.data, self.tables):
            directory.mkdir(parents=True, exist_ok=True)
        return self


def _create_run_directory(output_directory: str | Path, calibration_run: str) -> Path:
    """Create and return a unique UTC-timestamped calibration run directory."""
    calibration = Path(output_directory) / calibration_run
    calibration.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    for duplicate in range(1000):
        suffix = "" if duplicate == 0 else f"_{duplicate:03d}"
        output = calibration / f"{timestamp}{suffix}"
        try:
            output.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return output
    raise FileExistsError(
        f"could not reserve a unique timestamped run directory in {calibration}"
    )


def run_experiment(
    config: dict[str, Any],
    experiment: str,
    *,
    retrain: bool = False,
    run_directory: str | Path | None = None,
) -> Path:
    """Run one analysis and return its timestamped output directory.

    Args:
        config: Validated experiment configuration.
        experiment: Either ``"var"`` or ``"wasserstein"``.
        retrain: Refit checkpoints when true.
        run_directory: Existing initialized run to reuse, or ``None`` to create one.

    Returns:
        Directory containing the analysis outputs and model checkpoints.
    """
    if experiment not in {"wasserstein", "var"}:
        raise ValueError("experiment must be 'wasserstein' or 'var'")
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    sources = [
        "src/data/vgsi.py",
        "src/garch.py",
        "src/vae/cvae.py",
        "src/vae/hvae.py",
        "src/vae/utils/nn.py",
        "src/vae/training.py",
        "src/distribution_metrics.py",
        "src/risk/arbitrage.py",
        "src/risk/portfolio.py",
        "src/risk/challengers.py",
        "src/risk/inference.py",
        "src/risk/vgsi_innovation_transport.py",
        "src/risk/value_at_risk.py",
        "src/risk/experiments.py",
    ]
    directory = Path(config["data_directory"])
    if config["path_ids"] is None:
        training_ids = {
            int(path.stem.removeprefix("path_"))
            for path in (directory / "training").glob("path_*.npz")
        }
        testing_ids = {
            int(path.stem.removeprefix("path_"))
            for path in (directory / "testing").glob("path_*.npz")
        }
        if not training_ids or training_ids != testing_ids:
            raise FileNotFoundError(
                f"training/testing VGSI path IDs are missing or unmatched in {directory}"
            )
        path_ids = sorted(training_ids)
    else:
        path_ids = config["path_ids"]
        missing = [
            directory / split / f"path_{path_id:03d}.npz"
            for path_id in path_ids
            for split in ("training", "testing")
            if not (directory / split / f"path_{path_id:03d}.npz").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "requested paired VGSI paths are missing: "
                + ", ".join(map(str, missing))
            )
    if run_directory is None:
        output = _create_run_directory(
            config["output_directory"], config["calibration_run"]
        )
        provenance = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in sources
        }
        (output / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        (output / "source_hashes.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
    else:
        output = Path(run_directory)
        saved_config = output / "config.json"
        if not output.is_dir() or not saved_config.is_file():
            raise ValueError(
                "run_directory must be an existing initialized experiment directory"
            )
        recorded = json.loads(saved_config.read_text(encoding="utf-8"))
        if json.dumps(recorded, sort_keys=True) != json.dumps(config, sort_keys=True):
            raise ValueError("run_directory was created with a different configuration")
    layout = RunLayout(output).create()
    log.info(
        "Starting %s experiment: %d paired simulation(s), one terminal forecast each, "
        "retrain=%s; outputs=%s",
        experiment,
        len(path_ids),
        retrain,
        output,
    )
    destination = layout.data / f"{experiment}.csv"
    arbitrage_name = "arbitrage" if experiment == "var" else "wasserstein_arbitrage"
    arbitrage_destination = layout.data / f"{arbitrage_name}.csv"
    rows: list[dict[str, Any]] = (
        pd.read_csv(destination).to_dict("records")
        if destination.exists() and not retrain
        else []
    )
    arbitrage_rows: list[dict[str, Any]] = (
        pd.read_csv(arbitrage_destination).to_dict("records")
        if arbitrage_destination.exists() and not retrain
        else []
    )
    sampling = config["sampling"]
    common_spot_mode = not config["independent_dgp_spot_law"]
    neural_methods = _enabled_neural_methods(config)
    for path_id in tqdm(
        path_ids,
        desc=f"Running {experiment}",
        unit="path",
        dynamic_ncols=True,
    ):
        simulation = load_vgsi_simulation(directory, path_id)
        training_path = simulation.training
        path = simulation.testing
        file = simulation.training_file
        if np.any(_dividends(training_path) != 0) or np.any(_dividends(path) != 0):
            raise NotImplementedError(
                "experiment P&L currently requires zero dividends, as in the supplied archives"
            )
        volatility_settings = _volatility_settings(config, training_path)
        _, features = _experiment_features(
            training_path, config["rv_windows"], **volatility_settings
        )
        n_assets = features.x.shape[1]
        observed_names = n_assets - 2
        hidden_asset = n_assets - 1
        sibling_asset = hidden_asset - 1
        if observed_names < 1:
            raise ValueError(
                "experiments require an index and at least two single names"
            )
        train_size, validation_size = _chronological_split_sizes(
            len(features.x),
            config["validation_fraction"],
            config["_pair_limit"],
        )
        # HS/FHS need no validation set: PCA, filter calibration and the filter
        # state use every transition in the training archive.
        training_archive_shocks = path_shocks(training_path)
        if config["challengers"]["pca"]["n_components"] >= len(
            training_archive_shocks
        ):
            raise ValueError(
                "challengers.pca.n_components must be smaller than the training "
                "archive size"
            )
        seed = _seed(config["seed"], path_id, 0)
        data = make_loaders(
            features,
            train_size,
            validation_size,
            config["batch_size"],
            seed,
            observed_names=observed_names,
        )
        testing_shocks = path_shocks(path)
        testing_scenario_ids = np.arange(len(testing_shocks), dtype=np.int64)
        historical_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for proxy, asset in (("IDXPX", 0), ("SNPX", sibling_asset)):
            proxy_inputs = (
                _proxy_hidden_iv(training_archive_shocks, asset),
                _proxy_hidden_iv(testing_shocks, asset),
            )
            for label, values in zip(
                ("training", "testing"), proxy_inputs, strict=True
            ):
                _validate_historical_shocks(values, label=label, proxy=proxy)
            historical_inputs[proxy] = proxy_inputs
        log.info(
            "path_%03d training: %d usable observations after %d-day warm-up, "
            "%d assets (%d fitted names, SN %d always masked), %d IV-shock/%d "
            "condition features per asset; train=%d (origins %d..%d), "
            "validation=%d (%.1f%%, origins %d..%d), "
            "batch_size=%d, %d train batches/epoch; "
            "conditions use current log-IV, %s and spot return",
            path_id,
            len(features.origins),
            max(config["rv_windows"]),
            features.x.shape[1],
            observed_names,
            hidden_asset,
            features.x.shape[-1],
            features.c.shape[-1],
            data.train_size,
            features.origins[0],
            features.origins[data.train_size - 1],
            data.validation_size,
            100 * config["validation_fraction"],
            features.origins[data.train_size],
            features.origins[data.train_size + data.validation_size - 1],
            config["batch_size"],
            len(data.loaders["train"]),
            config["hvae"]["volatility_condition"],
        )
        model = _fit_model(
            file, features, data, config, layout.training, seed, retrain
        )
        hvae_checkpoint = layout.training / f"{file.stem}.pt"
        hvae_checkpoint_hash = _file_sha256(hvae_checkpoint)
        cascade_data = None
        cascade = None
        cascade_checkpoint_hash = None
        checkpoints = [hvae_checkpoint]
        if config["include_cvae"]:
            cascade_data = make_cvae_cascade_loaders(
                data, config["batch_size"], _seed(seed, 10)
            )
            cascade = _fit_cvae_cascade(
                file, features, cascade_data, config, layout.training, seed, retrain
            )
            cascade_checkpoint = layout.training / f"{file.stem}_cvae_cascade.pt"
            cascade_checkpoint_hash = _file_sha256(cascade_checkpoint)
            checkpoints.append(cascade_checkpoint)
        checkpoint_hash = _files_sha256(checkpoints)
        training_hash = _file_sha256(simulation.training_file)
        testing_hash = _file_sha256(simulation.testing_file)
        if any(
            row.get("checkpoint_sha256") != checkpoint_hash
            or row.get("testing_sha256") != testing_hash
            or row.get("scenario_protocol") != SCENARIO_PROTOCOL
            for row in [*rows, *arbitrage_rows]
            if row["path_id"] == path_id
        ):
            rows = [row for row in rows if row["path_id"] != path_id]
            arbitrage_rows = [
                row for row in arbitrage_rows if row["path_id"] != path_id
            ]
        challengers = {}
        scenario_pools = {}
        for proxy in ("IDXPX", "SNPX"):
            training_shocks, proxy_testing_shocks = historical_inputs[proxy]
            for method, options in (("HS", {}), ("FHS", _fhs_options(config))):
                name = f"{method}_{proxy}"
                challenger = PCAHistoricalSimulation(
                    config["challengers"]["pca"]["n_components"], **options
                ).fit(training_shocks)
                challengers[name] = challenger
                # The filter state continues from the training archive's
                # terminal row, which is the testing archive's first date.
                scenario_pools[name] = challenger.scenario_pool(
                    training_shocks[:0],
                    proxy_testing_shocks,
                    scenario_ids=testing_scenario_ids,
                )
        canonical_fhs_pool = scenario_pools["FHS_IDXPX"]
        available_spot_scenarios = len(canonical_fhs_pool.shocks)
        for name, pool in scenario_pools.items():
            if (
                len(pool.shocks) != available_spot_scenarios
                or available_spot_scenarios != len(testing_shocks)
                or not np.array_equal(pool.scenario_ids, testing_scenario_ids)
            ):
                raise RuntimeError(
                    f"{name} must retain every testing scenario exactly once"
                )
        canonical_fhs_spots = canonical_fhs_pool.shocks[..., -1]
        if not np.array_equal(
            scenario_pools["FHS_SNPX"].shocks[..., -1], canonical_fhs_spots
        ):
            raise RuntimeError(
                "FHS proxy variants must share the observable testing spot scenarios"
            )
        scenario_indices = _historical_scenario_indices(
            available_spot_scenarios, requested=sampling["model_samples"]
        )
        model_sample_count = len(scenario_indices)
        scenario_ids = canonical_fhs_pool.scenario_ids[scenario_indices]
        if not config["independent_dgp_spot_law"] and any(
            sampling[key] != model_sample_count
            for key in ("model_samples", "oracle_samples", "density_samples")
        ):
            raise ValueError(
                "common transported-spot mode requires all sampling budgets to "
                f"equal the {model_sample_count} evaluated scenario rows"
            )
        var_methods = _enabled_var_methods(config, neural_methods, tuple(challengers))
        evaluated_methods = (
            var_methods if experiment == "var" else (*neural_methods, *challengers)
        )
        sample_counts = dict.fromkeys(evaluated_methods, model_sample_count)
        if experiment == "wasserstein":
            sample_counts.update(
                dgp=sampling["model_samples"],
                dgp_reference=sampling["density_samples"],
            )
        local_origin = len(path.times) - 1
        origin = int(path.metadata.get("start_step", 0)) + local_origin
        arbitrage_completed = _complete_arbitrage_origins(
            arbitrage_rows,
            path_id=path_id,
            n_assets=n_assets,
            sample_counts=sample_counts,
        )
        cached = [
            row
            for row in rows
            if int(row["path_id"]) == path_id and int(row["origin"]) == origin
        ]
        if experiment == "wasserstein":
            expected_results = {
                (method, "joint_iv")
                for method in (*neural_methods, *challengers, "dgp")
            }
            actual_results = {(row["method"], row["distribution"]) for row in cached}
        else:
            portfolio_names = {
                portfolio.name
                for portfolio in build_portfolios(
                    path,
                    local_origin,
                    config["portfolio"],
                    current_iv=observable_current_iv(path, local_origin),
                )
            }
            expected_results = {
                (method, portfolio, confidence, pnl_component)
                for method in var_methods
                for portfolio in portfolio_names
                for confidence in config["confidence"]
                for pnl_component in ("total", "iv_related")
            }
            actual_results = {
                (
                    row["method"],
                    row["portfolio"],
                    row["confidence"],
                    row.get("pnl_component"),
                )
                for row in cached
            }
        if (
            actual_results == expected_results
            and (path_id, origin) in arbitrage_completed
        ):
            log.info(
                "Reusing saved %s results: path_%03d at terminal origin %d; "
                "simulation skipped",
                experiment,
                path_id,
                origin,
            )
            continue
        rows = [
            row
            for row in rows
            if (int(row["path_id"]), int(row["origin"])) != (path_id, origin)
        ]
        arbitrage_rows = [
            row
            for row in arbitrage_rows
            if (int(row["path_id"]), int(row["origin"])) != (path_id, origin)
        ]
        canonical_fhs_model = challengers["FHS_IDXPX"]
        terminal_spot_variance = canonical_fhs_pool.terminal_variance[
            canonical_fhs_model.n_components :
        ]
        spot_scale = canonical_fhs_model.scale_[..., -1]
        if terminal_spot_variance.shape != spot_scale.shape:
            raise RuntimeError("joint FHS terminal spot variance has an invalid shape")
        base = {
            "path_id": path_id,
            "path_seed": int(path.metadata.get("path_seed", path_id)),
            "origin": origin,
            "time": float(path.times[local_origin]),
            "model_seed": seed,
            "scenario_protocol": SCENARIO_PROTOCOL,
            "scenario_ids_sha256": _array_sha256(scenario_ids),
            "historical_scenario_count": available_spot_scenarios,
            "evaluated_scenario_count": model_sample_count,
            "spot_fhs_history_count": available_spot_scenarios,
            "fhs_method": config["challengers"]["fhs_method"],
            "terminal_mean_spot_fhs_variance": float(
                np.mean(spot_scale**2 * terminal_spot_variance) / path.dt
            ),
            "training_sha256": training_hash,
            "testing_sha256": testing_hash,
            "checkpoint_sha256": checkpoint_hash,
            "hvae_checkpoint_sha256": hvae_checkpoint_hash,
            "cvae_cascade_checkpoint_sha256": cascade_checkpoint_hash,
        }
        simulation_started = time.perf_counter()
        log.info(
            "Simulating path_%03d at test-terminal origin %d: %d scenarios/method, "
            "%d oracle draws; joint-FHS pool=%d observable test rows",
            path_id,
            origin,
            model_sample_count,
            sampling["oracle_samples"],
            available_spot_scenarios,
        )
        continuation = oracle_continuation(
            path,
            local_origin,
            max(sampling["oracle_samples"], model_sample_count),
            _seed(seed, origin, 1),
        )
        shocks = {
            name: pool.shocks[scenario_indices].copy()
            for name, pool in scenario_pools.items()
        }
        for name, values in shocks.items():
            proxy = 0 if name.endswith("IDXPX") else sibling_asset
            values[:, hidden_asset, :-1] = values[:, proxy, :-1]
        target_spots = canonical_fhs_spots[scenario_indices].copy()
        direct_oracle_spot_returns = np.column_stack(
            (
                continuation.index_log_return,
                continuation.name_log_return,
            )
        )
        true_spot_returns = direct_oracle_spot_returns[:model_sample_count]
        if config["var_spot_law"] == "fhs_ot":
            # TODO(Marco): Replace the sampled target with deterministic P-law
            # quantiles from numerical inverse CDFs. The index is shifted VG under P;
            # each name is shifted beta * index VG + residual VG, so its marginal
            # requires convolution or characteristic-function inversion.
            target_spots = quantile_map_marginals(target_spots, true_spot_returns)
            log.info(
                "Mapped path_%03d joint-FHS spot ranks to %d paired "
                "VG-under-P marginal draws",
                path_id,
                model_sample_count,
            )
        elif config["var_spot_law"] == "vgsi_innovation_transport":
            transported_spots = transport_vgsi_spot_scenarios(
                path, origin=local_origin
            )
            if transported_spots.shape != canonical_fhs_spots.shape:
                raise RuntimeError(
                    "transported VGSI spots must align with the complete testing history"
                )
            if np.any(scenario_ids < 0) or np.any(
                scenario_ids >= len(transported_spots)
            ):
                raise RuntimeError(
                    "historical scenario IDs must index transported innovation rows"
                )
            target_spots = transported_spots[scenario_ids].copy()
            log.info(
                "Transported %d path_%03d testing innovation rows through "
                "terminal P-law origin %d",
                model_sample_count,
                path_id,
                origin,
            )
        base.update(
            fhs_dgp_spot_pearson_correlation_rmse=_correlation_matrix_rmse(
                canonical_fhs_spots[scenario_indices], true_spot_returns
            ),
            common_dgp_spot_pearson_correlation_rmse=_correlation_matrix_rmse(
                target_spots, true_spot_returns
            ),
            fhs_dgp_spot_spearman_correlation_rmse=_correlation_matrix_rmse(
                canonical_fhs_spots[scenario_indices],
                true_spot_returns,
                rank=True,
            ),
            common_dgp_spot_spearman_correlation_rmse=_correlation_matrix_rmse(
                target_spots, true_spot_returns, rank=True
            ),
        )
        # All controlled methods receive the same row-aligned spot scenarios.
        # FHS-OT preserves historical ranks; innovation transport preserves the
        # stored spot/IV innovation pairing.
        for values in shocks.values():
            values[..., -1] = target_spots
        base["common_spot_sha256"] = _array_sha256(target_spots)
        direct_oracle_spot_hash = _array_sha256(
            direct_oracle_spot_returns[: sampling["oracle_samples"]]
        )
        base["spot_law"] = config["var_spot_law"]
        base["independent_dgp_spot_law"] = config[
            "independent_dgp_spot_law"
        ]
        if experiment == "var":
            oracle_spot_source = (
                config["var_spot_law"]
                if common_spot_mode
                else "direct_dgp_continuation"
            )
            oracle_spot_hash = (
                base["common_spot_sha256"]
                if common_spot_mode
                else direct_oracle_spot_hash
            )
            oracle_scenario_count = (
                model_sample_count
                if common_spot_mode
                else sampling["oracle_samples"]
            )
            for component in ("total", "iv_related"):
                base[f"{component}_oracle_spot_source"] = oracle_spot_source
                base[f"{component}_oracle_spot_sha256"] = oracle_spot_hash
                base[f"{component}_oracle_scenario_count"] = oracle_scenario_count

        common_reference_continuation = None
        if common_spot_mode:
            common_reference_continuation = transport_vgsi_continuation(
                path,
                origin=local_origin,
                scenario_ids=scenario_ids,
                state_seed=_seed(seed, origin, 10),
            )
            common_oracle_returns = np.column_stack(
                (
                    common_reference_continuation.index_log_return,
                    common_reference_continuation.name_log_return,
                )
            )
            if not np.allclose(
                common_oracle_returns,
                target_spots,
                rtol=0.0,
                atol=1e-14,
            ):
                raise RuntimeError(
                    "common DGP continuation must reproduce the selected spot rows"
                )
        condition = terminal_condition(
            path, config["rv_windows"], **volatility_settings
        )
        if cascade is not None:
            shocks["CVAE_HIST"] = _cvae_cascade_shocks(
                cascade,
                data,
                condition,
                model_sample_count,
                _seed(seed, origin, 8),
                target_spots,
            )
        shocks["HVAE"] = _model_shocks(
            model,
            data,
            condition,
            model_sample_count,
            _seed(seed, origin, 2),
            target_spots,
        )
        if any(
            not np.array_equal(values[..., -1], target_spots)
            for values in shocks.values()
        ):
            raise RuntimeError(
                "controlled methods must use the common spot rows exactly"
            )
        if experiment == "var" and config["include_control"]:
            control_seed = _seed(seed, origin, 12)
            shocks["CONTROL"], control_provenance = _control_shocks(
                path,
                local_origin,
                scenario_ids,
                model_sample_count,
                config,
                control_seed,
            )
            if common_spot_mode and not np.allclose(
                shocks["CONTROL"][..., -1], target_spots, rtol=0.0, atol=1e-14
            ):
                raise RuntimeError(
                    "CONTROL must use the common transported spot rows"
                )
            if common_spot_mode:
                shocks["CONTROL"][..., -1] = target_spots
                # Hash the canonical conditioning rows, avoiding exp/log round-trip
                # differences in the continuation's reconstructed absolute spots.
                control_provenance["control_spot_sha256"] = base[
                    "common_spot_sha256"
                ]
            base.update(control_provenance)
        log.info(
            "Scenario draws ready (%.1fs); %s",
            time.perf_counter() - simulation_started,
            (
                f"pricing {sampling['density_samples']} reference and "
                f"{sampling['model_samples']} independent DGP benchmark surfaces; "
                f"computing MMD and sliced W2 with {sampling['projections']} projections"
                if experiment == "wasserstein"
                else f"repricing portfolios for VaR at {config['confidence']}"
            ),
        )
        if experiment == "wasserstein":
            if common_spot_mode:
                if common_reference_continuation is None:
                    raise RuntimeError("common DGP continuation was not constructed")
                reference_continuation = common_reference_continuation
                benchmark = transport_vgsi_continuation(
                    path,
                    origin=local_origin,
                    scenario_ids=scenario_ids,
                    state_seed=_seed(seed, origin, 11),
                )
                reference_count = benchmark_count = model_sample_count
                reference_spot_source = benchmark_spot_source = config[
                    "var_spot_law"
                ]
                reference_spot_hash = benchmark_spot_hash = base[
                    "common_spot_sha256"
                ]
            else:
                reference_continuation = continuation
                benchmark = oracle_continuation(
                    path,
                    local_origin,
                    sampling["model_samples"],
                    _seed(seed, origin, 6),
                )
                reference_count = sampling["density_samples"]
                benchmark_count = sampling["model_samples"]
                reference_spot_source = benchmark_spot_source = (
                    "direct_dgp_continuation"
                )
                reference_spot_hash = _array_sha256(
                    direct_oracle_spot_returns[:reference_count]
                )
                benchmark_spot_hash = _array_sha256(
                    np.column_stack(
                        (benchmark.index_log_return, benchmark.name_log_return)
                    )
                )
            reference = oracle_shocks(
                path,
                local_origin,
                reference_continuation,
                reference_count,
                sampling["pricing_chunk_size"],
            )
            shocks["dgp"] = oracle_shocks(
                path,
                local_origin,
                benchmark,
                benchmark_count,
                sampling["pricing_chunk_size"],
            )
            if common_spot_mode:
                for label, values in (
                    ("dgp_reference", reference),
                    ("dgp", shocks["dgp"]),
                ):
                    if not np.allclose(
                        values[..., -1], target_spots, rtol=0.0, atol=1e-14
                    ):
                        raise RuntimeError(
                            f"{label} must use the common transported spot rows"
                        )
            base.update(
                dgp_reference_spot_source=reference_spot_source,
                dgp_reference_spot_sha256=reference_spot_hash,
                dgp_reference_scenario_count=reference_count,
                dgp_benchmark_spot_source=benchmark_spot_source,
                dgp_benchmark_spot_sha256=benchmark_spot_hash,
                dgp_benchmark_scenario_count=benchmark_count,
            )
            _wasserstein_rows(
                rows, base, reference, shocks, data, config, _seed(seed, origin, 5)
            )
            estimated_iv = observable_current_iv(path, local_origin)
            iv_samples = {
                name: scenario_surfaces(path.spots[local_origin], estimated_iv, values)[
                    1
                ]
                for name, values in shocks.items()
                if name != "dgp"
            }
            iv_samples.update(
                {
                    name: scenario_surfaces(
                        path.spots[local_origin], path.iv[local_origin], values
                    )[1]
                    for name, values in {
                        "dgp": shocks["dgp"],
                        "dgp_reference": reference,
                    }.items()
                }
            )
            diagnostics, origin_arbitrage = _scenario_arbitrage_rows(
                base, path, local_origin, iv_samples
            )
            for row in rows:
                if (row["path_id"], row["origin"]) == (path_id, origin):
                    row.update(diagnostics[row["method"]])
        else:
            current_iv = observable_current_iv(path, local_origin)
            oracle_continuation_sample = (
                common_reference_continuation
                if common_spot_mode
                else continuation
            )
            if oracle_continuation_sample is None:
                raise RuntimeError("VaR oracle continuation was not constructed")
            oracle_count = (
                model_sample_count
                if common_spot_mode
                else sampling["oracle_samples"]
            )
            oracle_surfaces = oracle_surface_scenarios(
                path,
                oracle_continuation_sample,
                oracle_count,
                sampling["pricing_chunk_size"],
            )
            origin_arbitrage = _var_rows(
                rows,
                base,
                path,
                local_origin,
                oracle_surfaces,
                shocks,
                config,
                current_iv=current_iv,
            )
        arbitrage_rows.extend(origin_arbitrage or [])
        if arbitrage_rows:
            _write_csv(pd.DataFrame(arbitrage_rows), arbitrage_destination)
        _write_csv(pd.DataFrame(rows), destination)
        log.info(
            "%s path_%03d terminal origin %d completed in %.1fs; results saved to %s",
            experiment,
            path_id,
            origin,
            time.perf_counter() - simulation_started,
            destination,
        )
    frame = pd.DataFrame(rows)
    _write_csv(
        summarize_results(frame, experiment),
        layout.data / f"{experiment}_summary.csv",
    )
    if experiment == "var":
        for component, subset in frame.groupby("pnl_component", sort=False):
            _write_csv(subset, layout.data / f"var_{component}.csv")
            _write_csv(
                summarize_results(subset, "var"),
                layout.data / f"var_{component}_summary.csv",
            )
        measures = _write_var_measure_tables(frame, layout.tables)
        _write_csv(measures, layout.data / "var_total_measures.csv")
    if arbitrage_rows:
        _write_csv(
            summarize_arbitrage(pd.DataFrame(arbitrage_rows)),
            layout.data / f"{arbitrage_name}_summary.csv",
        )
    _plot_results(frame, layout.figures, experiment)
    log.info(
        "Finished %s experiment in %.1fs", experiment, time.perf_counter() - started
    )
    return output


def run_experiments(config: dict[str, Any], *, retrain: bool = False) -> Path:
    """Run both analyses and return their shared timestamped output directory."""
    output = run_experiment(config, "var", retrain=retrain)
    return run_experiment(
        config,
        "wasserstein",
        retrain=False,
        run_directory=output,
    )


def _write_csv(frame: pd.DataFrame, destination: Path) -> None:
    """Replace a complete CSV, preserving its previous version on write failure."""
    temporary = destination.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(destination)


def _complete_arbitrage_origins(
    rows: list[dict[str, Any]],
    *,
    path_id: int,
    n_assets: int,
    sample_counts: dict[str, int],
) -> set[tuple[int, int]]:
    """Require each method/asset count row before reusing an origin's results."""
    assets = ["index", *(f"sn_{asset}" for asset in range(1, n_assets))]
    expected = {(method, asset) for method in sample_counts for asset in assets}
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if int(row["path_id"]) == path_id:
            grouped.setdefault(int(row["origin"]), []).append(row)
    return {
        (path_id, origin)
        for origin, group in grouped.items()
        if len(group) == len(expected)
        and {(row["method"], row["asset"]) for row in group} == expected
        and all(
            row["scenario_count"] == sample_counts[row["method"]]
            and row.get("detector") == "cohen_reisinger_wang"
            and row.get("interpolation") == "none"
            for row in group
        )
    }


def summarize_results(frame: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """Summarize the single terminal estimate per simulation and comparison.

    Density summaries report mean joint sliced W2 and RBF MMD for IV alone. VaR
    summaries keep total and scenario-spot IV-related P&L separate and report
    signed bias, MAE and RMSE in unit-gross-vega01 portfolio-value units.
    """
    if experiment not in {"wasserstein", "var"}:
        raise ValueError("experiment must be 'wasserstein' or 'var'")
    keys = ["path_id"] if "path_id" in frame else []
    if experiment == "wasserstein":
        keys += ["distribution" if "distribution" in frame else "asset", "method"]
    else:
        keys += (["pnl_component"] if "pnl_component" in frame else [])
        keys += (["portfolio"] if "portfolio" in frame else []) + [
            "method",
            "confidence",
        ]
    values = frame.copy()
    if "origin" not in values:
        values["origin"] = np.arange(len(values))
    grouped = values.groupby(keys, sort=True, dropna=False)
    if experiment == "wasserstein":
        aggregations = {
            "n_origins": ("origin", "nunique"),
            "mean_sliced_w2": ("sliced_w2", "mean"),
        }
        if "mmd" in values:
            aggregations["mean_mmd"] = ("mmd", "mean")
        for target, source in (
            ("mean_arbitrage_count", "arbitrage_mean_count"),
            ("mean_arbitrage_rate", "arbitrage_rate"),
            ("mean_arbitrage_surface_rate", "arbitrage_surface_rate"),
            ("mean_arbitrage_penalty", "arbitrage_mean_penalty"),
        ):
            if source in values:
                aggregations[target] = (source, "mean")
        return grouped.agg(**aggregations).reset_index()
    values["absolute_error"] = values["error"].abs()
    values["squared_error"] = values["error"].pow(2)
    summary = (
        values.groupby(keys, sort=True, dropna=False)
        .agg(
            n_origins=("origin", "nunique"),
            bias=("error", "mean"),
            mae=("absolute_error", "mean"),
            mse=("squared_error", "mean"),
        )
        .reset_index()
    )
    summary["rmse"] = np.sqrt(summary.pop("mse"))
    diagnostics = {
        "mean_arbitrage_count": "arbitrage_mean_count",
        "mean_arbitrage_rate": "arbitrage_rate",
        "mean_arbitrage_surface_rate": "arbitrage_surface_rate",
        "mean_arbitrage_penalty": "arbitrage_mean_penalty",
    }
    available = {
        target: (source, "mean")
        for target, source in diagnostics.items()
        if source in values
    }
    if available:
        summary = summary.merge(
            grouped.agg(**available).reset_index(), on=keys, validate="one_to_one"
        )
    return summary


def summarize_arbitrage(frame: pd.DataFrame) -> pd.DataFrame:
    """Pool counts and summarize equally weighted per-origin residual penalties.

    Point and surface rates use pooled denominators. Penalty mean, population
    standard deviation and median operate on the mean penalty at each origin.
    Input rows contain one method/asset observation per origin, without portfolio
    or confidence repetitions.
    """
    keys = (["path_id"] if "path_id" in frame else []) + ["asset", "method"]
    aggregations: dict[str, tuple[str, Any]] = {
        "n_origins": ("origin", "nunique"),
        "scenario_count": ("scenario_count", "sum"),
        "surfaces_with_arbitrage": ("surfaces_with_arbitrage", "sum"),
        "mean_penalty": ("mean_penalty", "mean"),
        "std_penalty": ("mean_penalty", lambda values: values.std(ddof=0)),
        "median_penalty": ("mean_penalty", "median"),
        "tolerance": ("tolerance", "first"),
    }
    for coordinate in ("k", "m"):
        for bound, operation in (("min", "min"), ("max", "max")):
            column = f"{coordinate}_{bound}"
            if column in frame:
                aggregations[column] = (column, operation)
    for column in (
        "detector",
        "detector_version",
        "interpolation",
        "residual_normalization",
    ):
        if column in frame:
            aggregations[column] = (column, "first")
    families = [
        column.removesuffix("_violations")
        for column in frame
        if column.endswith("_violations")
        and f"{column.removesuffix('_violations')}_checks" in frame
    ]
    for kind in families:
        aggregations[f"{kind}_violations"] = (f"{kind}_violations", "sum")
        aggregations[f"{kind}_checks"] = (f"{kind}_checks", "sum")
        if kind != "total":
            aggregations[f"{kind}_mean_penalty"] = (f"{kind}_mean_penalty", "mean")
    summary = (
        frame.groupby(keys, sort=True, dropna=False).agg(**aggregations).reset_index()
    )
    for kind in families:
        summary[f"{kind}_violation_rate"] = summary[f"{kind}_violations"] / summary[
            f"{kind}_checks"
        ].replace(0, np.nan)
    summary["surface_violation_rate"] = (
        summary["surfaces_with_arbitrage"] / summary["scenario_count"]
    )
    return summary


def _seed(*keys: int) -> int:
    return int(np.random.SeedSequence(keys).generate_state(1)[0])


def _mmd_bandwidth(reference: np.ndarray, seed: int) -> float:
    """Use median positive pairwise distance from up to 1,024 reference draws."""
    if len(reference) > 1024:
        indices = np.random.default_rng(seed).choice(
            len(reference), 1024, replace=False
        )
        reference = reference[indices]
    distances = pdist(reference)
    positive = distances[distances > 0]
    # A point-mass reference has no pairwise scale; use one standardized unit.
    return float(np.median(positive)) if positive.size else 1.0


def _wasserstein_rows(
    rows: list[dict[str, Any]],
    base: dict[str, Any],
    reference: np.ndarray,
    shocks: dict[str, np.ndarray],
    data: VGSIData,
    config: dict[str, Any],
    seed: int,
) -> None:
    """Compare multivariate IV changes; spot columns never enter the metrics."""
    mean = np.concatenate((data.x_scaler.mean, data.x_scaler.mean[-1:]), axis=0)
    scale = np.concatenate((data.x_scaler.scale, data.x_scaler.scale[-1:]), axis=0)
    normalized_reference = (reference[..., :-1] - mean) / scale
    references = {
        "joint_iv": normalized_reference.reshape(len(reference), -1),
    }
    bandwidths = {
        distribution: _mmd_bandwidth(target, seed)
        for distribution, target in references.items()
    }
    for name, values in shocks.items():
        normalized = (values[..., :-1] - mean) / scale
        samples = {
            "joint_iv": normalized.reshape(len(values), -1),
        }
        for distribution, sample in samples.items():
            distance = sliced_wasserstein(
                sample,
                references[distribution],
                n_projections=config["sampling"]["projections"],
                seed=seed,
            )
            rows.append(
                dict(
                    base,
                    distribution=distribution,
                    method=name,
                    sliced_w2=distance,
                    mmd=maximum_mean_discrepancy(
                        sample,
                        references[distribution],
                        bandwidth=bandwidths[distribution],
                    ),
                    mmd_bandwidth=bandwidths[distribution],
                    n_samples=len(sample),
                    n_reference=len(reference),
                )
            )


def _var_rows(
    rows: list[dict[str, Any]],
    base: dict[str, Any],
    path: VGSIPath,
    origin: int,
    oracle_surfaces: tuple[np.ndarray, np.ndarray],
    shocks: dict[str, np.ndarray],
    config: dict[str, Any],
    *,
    current_iv: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Append total and scenario-spot IV-related VaR from one joint bank."""
    levels = config["confidence"]
    baseline_iv = (
        observable_current_iv(path, origin) if current_iv is None else current_iv
    )
    initial_spots = np.full(path.spots.shape[1], NORMALIZED_SPOT)
    surfaces = {
        name: scenario_surfaces(initial_spots, baseline_iv, values)
        for name, values in shocks.items()
    }
    diagnostics, arbitrage_rows = _scenario_arbitrage_rows(
        base, path, origin, {name: iv for name, (_, iv) in surfaces.items()}
    )
    native_oracle_spots, oracle_iv = oracle_surfaces
    oracle_spots = NORMALIZED_SPOT * native_oracle_spots / path.spots[origin]
    for portfolio in build_portfolios(
        path, origin, config["portfolio"], current_iv=baseline_iv
    ):
        initial = float(
            surface_portfolio_values(
                portfolio,
                initial_spots,
                baseline_iv,
                path.tenors,
                path.lkft,
                time=float(path.times[origin]),
                rate=path.config["r"],
                dividends=_dividends(path),
                bounds=config["portfolio"]["bounds"],
            )
        )
        oracle_total_values = surface_portfolio_values(
            portfolio,
            oracle_spots,
            oracle_iv,
            path.tenors,
            path.lkft,
            time=float(path.times[origin] + path.dt),
            rate=path.config["r"],
            dividends=_dividends(path),
            bounds=config["portfolio"]["bounds"],
        )
        oracle_frozen_iv = np.broadcast_to(
            baseline_iv, (len(oracle_spots),) + baseline_iv.shape
        )
        oracle_frozen_iv_values = surface_portfolio_values(
            portfolio,
            oracle_spots,
            oracle_frozen_iv,
            path.tenors,
            path.lkft,
            time=float(path.times[origin] + path.dt),
            rate=path.config["r"],
            dividends=_dividends(path),
            bounds=config["portfolio"]["bounds"],
        )
        reference_pnl = {
            "total": portfolio_pnl(
                oracle_total_values,
                initial,
                dt=path.dt,
                rate=path.config["r"],
            ),
            "iv_related": oracle_total_values - oracle_frozen_iv_values,
        }
        reference_losses = {
            component: -pnl for component, pnl in reference_pnl.items()
        }
        reference = {
            component: value_at_risk(pnl, levels)
            for component, pnl in reference_pnl.items()
        }
        controlled_spot_surfaces = {
            name: spots
            for name, (spots, _) in surfaces.items()
            if name != "CONTROL"
        }
        if controlled_spot_surfaces:
            common_spots = next(iter(controlled_spot_surfaces.values()))
            if any(
                not np.array_equal(spots, common_spots)
                for spots in controlled_spot_surfaces.values()
            ):
                raise ValueError(
                    "controlled methods must share exact row-wise spot scenarios"
                )
            if not config.get("independent_dgp_spot_law", False):
                if any(
                    not np.allclose(spots, common_spots, rtol=0.0, atol=1e-12)
                    for spots, _ in surfaces.values()
                ):
                    raise ValueError(
                        "CONTROL and estimated methods must share spot scenarios "
                        "in common mode"
                    )
                if not np.allclose(
                    oracle_spots, common_spots, rtol=0.0, atol=1e-12
                ):
                    raise ValueError(
                        "the VaR oracle and methods must share spot scenarios"
                    )
        for name, (spots, iv) in surfaces.items():
            total_values = surface_portfolio_values(
                portfolio,
                spots,
                iv,
                path.tenors,
                path.lkft,
                time=float(path.times[origin] + path.dt),
                rate=path.config["r"],
                dividends=_dividends(path),
                bounds=config["portfolio"]["bounds"],
            )
            frozen_iv = np.broadcast_to(
                baseline_iv, (len(spots),) + baseline_iv.shape
            )
            frozen_iv_values = surface_portfolio_values(
                portfolio,
                spots,
                frozen_iv,
                path.tenors,
                path.lkft,
                time=float(path.times[origin] + path.dt),
                rate=path.config["r"],
                dividends=_dividends(path),
                bounds=config["portfolio"]["bounds"],
            )
            estimated_pnl = {
                "total": portfolio_pnl(
                    total_values, initial, dt=path.dt, rate=path.config["r"]
                ),
                "iv_related": total_values - frozen_iv_values,
            }
            for component, pnl in estimated_pnl.items():
                estimate = value_at_risk(pnl, levels)
                for confidence, truth, prediction in zip(
                    levels, reference[component], estimate, strict=True
                ):
                    losses = reference_losses[component]
                    rows.append(
                        dict(
                            base,
                            portfolio=portfolio.name,
                            pnl_component=component,
                            method=name,
                            confidence=confidence,
                            oracle_var=float(truth),
                            estimated_var=float(prediction),
                            oracle_quantile_loss=quantile_loss(
                                losses, float(truth), float(confidence)
                            ),
                            estimated_quantile_loss=quantile_loss(
                                losses, float(prediction), float(confidence)
                            ),
                            exceedance_rate=exceedance_rate(
                                losses, float(prediction)
                            ),
                            error=float(prediction - truth),
                            absolute_error=float(abs(prediction - truth)),
                            initial_spot=NORMALIZED_SPOT,
                            gross_vega01=1.0,
                            **diagnostics[name],
                        )
                    )
    return arbitrage_rows


def _scenario_arbitrage_rows(
    base: dict[str, Any],
    path: VGSIPath,
    origin: int,
    iv_samples: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Check native IV nodes once per method and, when available, the next day."""
    aggregates = {}
    rows = []
    samples = dict(iv_samples)
    if origin + 1 < len(path.iv):
        samples["realized"] = path.iv[origin + 1 : origin + 2]
    for method, iv in samples.items():
        diagnostics = cohen_surface_arbitrage_diagnostics(
            iv, path.tenors, path.lkft, tolerance=ARBITRAGE_TOLERANCE
        )
        total = diagnostics.total_count
        n_surfaces = total.size
        n_checks = n_surfaces * diagnostics.total_checks
        violations = int(total.sum())
        affected = int(np.count_nonzero(total))
        aggregates[method] = dict(
            arbitrage_detector=diagnostics.detector,
            arbitrage_count=violations,
            arbitrage_checks=n_checks,
            arbitrage_surface_count=affected,
            arbitrage_surfaces=n_surfaces,
            arbitrage_rate=violations / n_checks,
            arbitrage_surface_rate=affected / n_surfaces,
            arbitrage_mean_count=violations / n_surfaces,
            arbitrage_mean_penalty=float(diagnostics.total_penalty.mean()),
            **{
                f"arbitrage_{family}_count": int(diagnostics.counts[family].sum())
                for family in CONSTRAINT_FAMILIES
            },
        )
        rows.extend(_surface_arbitrage_rows(base, method, iv, diagnostics))
    return aggregates, rows


def _surface_arbitrage_rows(
    base: dict[str, Any],
    method: str,
    iv: np.ndarray,
    diagnostics: CohenArbitrageDiagnostics,
) -> list[dict[str, Any]]:
    """Summarize already checked surfaces once for each asset, with no repricing."""
    rows = []
    for asset in range(iv.shape[1]):
        row = dict(
            base,
            method=method,
            asset="index" if asset == 0 else f"sn_{asset}",
            scenario_count=len(iv),
            surfaces_with_arbitrage=int(
                np.count_nonzero(diagnostics.total_count[:, asset])
            ),
            mean_penalty=float(diagnostics.total_penalty[:, asset].mean()),
            k_min=float(diagnostics.normalized_strikes.min()),
            k_max=float(diagnostics.normalized_strikes.max()),
            tolerance=diagnostics.tolerance,
            detector=diagnostics.detector,
            detector_version=diagnostics.detector_version,
            interpolation=diagnostics.interpolation,
            residual_normalization=diagnostics.residual_normalization,
        )
        row["surface_violation_rate"] = row["surfaces_with_arbitrage"] / len(iv)
        for kind in CONSTRAINT_FAMILIES:
            row[f"{kind}_violations"] = int(diagnostics.counts[kind][:, asset].sum())
            row[f"{kind}_checks"] = int(diagnostics.checks[kind] * len(iv))
            row[f"{kind}_mean_penalty"] = float(
                diagnostics.penalties[kind][:, asset].mean()
            )
        row["total_violations"] = sum(
            row[f"{kind}_violations"] for kind in CONSTRAINT_FAMILIES
        )
        row["total_checks"] = sum(row[f"{kind}_checks"] for kind in CONSTRAINT_FAMILIES)
        rows.append(row)
    return rows


_VAR_METHOD_ORDER = (
    "CONTROL",
    "HVAE",
    "CVAE_HIST",
    "FHS_IDXPX",
    "FHS_SNPX",
    "HS_IDXPX",
    "HS_SNPX",
)
_VAR_METHOD_STYLES = {
    "CONTROL": ("CONTROL", "#4d4d4d", "X"),
    "HVAE": ("HVAE", "#0072b2", "o"),
    "CVAE_HIST": ("CVAE-HIST", "#6f4e7c", "P"),
    "FHS_IDXPX": ("FHS-IDX", "#d55e00", "s"),
    "FHS_SNPX": ("FHS-SN", "#009e73", "D"),
    "HS_IDXPX": ("HS-IDX", "#cc79a7", "^"),
    "HS_SNPX": ("HS-SN", "#e69f00", "v"),
}
_DISTRIBUTION_METHOD_ORDER = ("dgp", *_VAR_METHOD_ORDER)
_DISTRIBUTION_METHOD_LABELS = {
    "dgp": "DGP",
}
_VAR_PORTFOLIO_PATTERNS = (
    (re.compile(r"delta_hedged_atm_straddle_sn_(\d+)"), "SN{} ATM\nstraddle"),
    (
        re.compile(r"vega_matched_risk_reversal_sn_(\d+)"),
        "SN{} x = ±0.40\nrisk reversal",
    ),
    (
        re.compile(r"vega_matched_volatility_butterfly_sn_(\d+)"),
        "SN{} x = ±0.40\nbutterfly",
    ),
    (
        re.compile(r"vega_matched_straddle_calendar_sn_(\d+)"),
        "SN{} 1M x 1Y\ncalendar",
    ),
    (
        re.compile(r"vega_matched_straddle_sn_(\d+)_vs_index"),
        "SN{}-index\nstraddle spread",
    ),
    (
        re.compile(r"vega_matched_straddle_sn_(\d+)_vs_sn_(\d+)"),
        "SN{}-SN{}\nstraddle spread",
    ),
)
_VAR_COMPONENT_LABELS = {
    "total": "Total",
    "iv_related": "IV-related (at scenario spot)",
}
_VAR_BOOTSTRAP_REPETITIONS = 10_000
_VAR_MEASURE_BOOTSTRAP_REPETITIONS = 100_000
_VAR_BOOTSTRAP_SEED = 20261118
_VAR_RATIO_BOUNDS = (0.5, 2.0)
_VAR_RATIO_TICKS = (0.5, 0.75, 1.0, 1.5, 2.0)
_VAR_LOG_ERROR_BOUNDS = tuple(float(value) for value in np.log(_VAR_RATIO_BOUNDS))
_VAR_LOG_ERROR_TICKS = tuple(float(value) for value in np.log(_VAR_RATIO_TICKS))
_VAR_ERROR_PERCENTILES = (0.10, 0.90)


def _var_log_ratio(frame: pd.DataFrame) -> pd.Series:
    """Return signed log estimated/true VaR ratios for valid positive pairs."""
    oracle = pd.to_numeric(frame["oracle_var"], errors="coerce")
    estimate = pd.to_numeric(frame["estimated_var"], errors="coerce")
    valid = (
        np.isfinite(oracle)
        & np.isfinite(estimate)
        & oracle.gt(0.0)
        & estimate.gt(0.0)
    )
    log_ratio = pd.Series(np.nan, index=frame.index, dtype=float)
    log_ratio.loc[valid] = np.log(estimate.loc[valid]) - np.log(oracle.loc[valid])
    return log_ratio


def _var_path_log_ratios(frame: pd.DataFrame) -> pd.Series:
    """Average signed log VaR ratios within each independent DGP path."""
    values = pd.DataFrame(
        {"log_ratio": _var_log_ratio(frame)}, index=frame.index
    ).dropna()
    if values.empty:
        return pd.Series(dtype=float, name="log_ratio")
    if "path_id" not in frame:
        values.index = np.arange(len(values))
        return values["log_ratio"]
    values["path_id"] = frame.loc[values.index, "path_id"]
    return values.groupby("path_id", sort=True)["log_ratio"].mean()


def _var_ratio_interval(
    log_ratios: np.ndarray,
    *,
    generator: np.random.Generator,
    repetitions: int = _VAR_BOOTSTRAP_REPETITIONS,
) -> tuple[float, float, float]:
    """Return geometric mean VaR ratio and its path-bootstrap interval."""
    values = np.asarray(log_ratios, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("log_ratios must be a nonempty finite vector")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    draws = values[generator.integers(values.size, size=(repetitions, values.size))]
    estimate = np.exp(values.mean())
    bootstrap = np.exp(draws.mean(axis=1))
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return float(estimate), float(low), float(high)


def _var_log_error_interval(
    log_errors: np.ndarray,
) -> tuple[float, float, float]:
    """Return mean log error and its empirical 10th--90th percentile interval."""
    values = np.asarray(log_errors, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("log_errors must be a nonempty finite vector")
    low, high = np.quantile(
        values, _VAR_ERROR_PERCENTILES, method="linear"
    )
    return float(values.mean()), float(low), float(high)


def _var_methods(frame: pd.DataFrame) -> list[str]:
    present = set(frame["method"].dropna().astype(str))
    return [method for method in _VAR_METHOD_ORDER if method in present] + sorted(
        present.difference(_VAR_METHOD_ORDER)
    )


def _var_method_style(method: str, index: int) -> tuple[str, str, str]:
    if method in _VAR_METHOD_STYLES:
        return _VAR_METHOD_STYLES[method]
    fallback_colors = ("#b279a2", "#ff9da6", "#9d755d", "#bab0ac")
    fallback_markers = ("P", "X", "<", ">")
    return (
        method,
        fallback_colors[index % len(fallback_colors)],
        fallback_markers[index % len(fallback_markers)],
    )


def _distribution_method_style(method: str, index: int) -> tuple[str, str, str]:
    """Return the label, observation color, and marker for a distribution method."""
    if method == "dgp":
        return _DISTRIBUTION_METHOD_LABELS[method], "#4d4d4d", "o"
    label, color, marker = _var_method_style(method, index)
    return _DISTRIBUTION_METHOD_LABELS.get(method, label), color, marker


def _distribution_methods(methods: Sequence[str]) -> list[str]:
    """Put DGP and neural methods first, preserving challenger order."""
    present = set(methods)
    ordered = [method for method in _DISTRIBUTION_METHOD_ORDER if method in present]
    return ordered + sorted(present.difference(_DISTRIBUTION_METHOD_ORDER))


def _var_portfolios_equivalent(
    frame: pd.DataFrame, first: str, second: str
) -> bool:
    """Return whether two portfolios have the same matched VaR observations."""
    keys = [
        column
        for column in ("path_id", "origin", "pnl_component", "confidence", "method")
        if column in frame
    ]
    if not keys:
        return False
    value_columns = ["oracle_var", "estimated_var"]
    left = frame.loc[frame["portfolio"].eq(first), keys + value_columns]
    right = frame.loc[frame["portfolio"].eq(second), keys + value_columns]
    if (
        left.empty
        or right.empty
        or left.duplicated(keys).any()
        or right.duplicated(keys).any()
    ):
        return False
    left = left.set_index(keys).sort_index()
    right = right.set_index(keys).sort_index()
    if not left.index.equals(right.index):
        return False
    return all(
        np.allclose(
            pd.to_numeric(left[column], errors="coerce"),
            pd.to_numeric(right[column], errors="coerce"),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        )
        for column in value_columns
    )


def _var_portfolios(
    frame: pd.DataFrame, *, collapse_equivalent: bool = True
) -> list[tuple[str, str]]:
    """Return ordered portfolio keys and concise publication labels."""
    present = set(frame["portfolio"].dropna().astype(str))

    def metadata(portfolio: str) -> tuple[int, str]:
        for order, (pattern, label) in enumerate(_VAR_PORTFOLIO_PATTERNS):
            match = pattern.fullmatch(portfolio)
            if match is not None:
                return order, label.format(*match.groups())
        return len(_VAR_PORTFOLIO_PATTERNS), portfolio.replace("_", " ")

    ordered = sorted(present, key=lambda name: (metadata(name)[0], name))
    call = "delta_hedged_call_sn_5"
    put = "delta_hedged_put_sn_5"
    equivalent_options = collapse_equivalent and _var_portfolios_equivalent(
        frame, call, put
    )
    if equivalent_options:
        ordered.remove(put)
    return [
        (
            portfolio,
            (
                "Delta-hedged option\n(call = put)"
                if equivalent_options and portfolio == call
                else metadata(portfolio)[1]
            ),
        )
        for portfolio in ordered
    ]


def _latex_escape(text: str) -> str:
    """Escape data labels for use in LaTeX text mode."""
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "#": r"\#",
        "_": r"\_",
        "%": r"\%",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "±": r"$\pm$",
    }
    return "".join(replacements.get(char, char) for char in text)


def _var_bias_intervals(group: pd.DataFrame, confidence: float) -> dict[str, float]:
    """Bootstrap the two total-P&L biases over whole, independent paths."""
    bounds = {
        "conditional_coverage_bias_ci_low": np.nan,
        "conditional_coverage_bias_ci_high": np.nan,
        "log_var_bias_ci_low": np.nan,
        "log_var_bias_ci_high": np.nan,
    }
    if group["path_id"].nunique() < 2:
        return bounds

    log_ratios = _var_log_ratio(group).to_numpy()
    valid_log = np.isfinite(log_ratios).all()
    columns = [group["exceedance_rate"].to_numpy()]
    if valid_log:
        columns.append(log_ratios)
    means = bootstrap_path_means(
        np.column_stack(columns),
        group["path_id"],
        repetitions=_VAR_MEASURE_BOOTSTRAP_REPETITIONS,
        seed=_VAR_BOOTSTRAP_SEED,
    )

    # Coverage bias is an increasing affine transform of the mean breach rate.
    for side, quantile in (("low", 0.025), ("high", 0.975)):
        rate = np.quantile(means[:, 0], quantile)
        coverage = conditional_coverage_bias(rate, confidence)
        # Treat arithmetic roundoff at zero (e.g. 0.05 - (1 - 0.95)) as zero.
        bounds[f"conditional_coverage_bias_ci_{side}"] = (
            0.0 if abs(coverage) < 1e-12 else coverage
        )
        if valid_log:
            log_bias = float(np.quantile(means[:, 1], quantile))
            bounds[f"log_var_bias_ci_{side}"] = (
                0.0 if abs(log_bias) < 1e-14 else log_bias
            )
    return bounds


def _var_model_confidence_sets(
    portfolio_rows: pd.DataFrame, confidence: float
) -> dict[str, dict[str, bool]]:
    """Compare eligible methods within one portfolio and VaR level."""
    rows = portfolio_rows.set_index("method", append=True)
    oracle = rows["oracle_quantile_loss"]
    # Squaring before aggregation gives the same ranking as the reported RMSE.
    losses = {
        "relative_excess_quantile_loss": 100.0
        * (rows["estimated_quantile_loss"] / oracle.where(oracle > 0) - 1.0),
        "conditional_coverage_rmse": (rows["exceedance_rate"] - (1 - confidence)) ** 2,
        "log_var_rmse": _var_log_ratio(rows) ** 2,
    }
    results: dict[str, dict[str, bool]] = {}
    for metric, loss in losses.items():
        # Exclude an undefined method for this metric only. Keep every path.
        paired = loss.unstack("method").drop(columns="CONTROL", errors="ignore")
        paired = paired.dropna(axis="columns")
        paths = paired.index.get_level_values("path_id")
        results[metric] = {}
        if paths.nunique() < 2 or paired.shape[1] < 2:
            continue
        retained = model_confidence_set(
            paired.to_numpy(),
            paths,
            repetitions=_VAR_MEASURE_BOOTSTRAP_REPETITIONS,
            seed=_VAR_BOOTSTRAP_SEED,
            alpha=0.05,
        )
        results[metric] = dict(zip(paired.columns, retained.tolist(), strict=True))
    return results


def _write_var_measure_tables(frame: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Write total-P&L comparison tables and return their unrounded measures."""
    required = {
        "path_id",
        "origin",
        "portfolio",
        "pnl_component",
        "method",
        "confidence",
        "oracle_var",
        "estimated_var",
        "oracle_quantile_loss",
        "estimated_quantile_loss",
        "exceedance_rate",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "VaR measure tables require columns: " + ", ".join(sorted(missing))
        )
    total = frame.loc[frame["pnl_component"].eq("total")].copy()
    confidences = sorted(
        pd.to_numeric(total["confidence"], errors="raise").dropna().unique()
    )
    all_records: list[dict[str, Any]] = []
    for confidence in confidences:
        subset = total.loc[
            np.isclose(total["confidence"], confidence, rtol=0.0, atol=1e-10)
        ].copy()
        keys = ["path_id", "origin", "portfolio", "method"]
        if subset[keys].isna().any().any() or subset.duplicated(keys).any():
            raise ValueError(
                "VaR measures require unique, nonmissing "
                "path/portfolio/method observations"
            )
        numeric_columns = (
            "oracle_var",
            "estimated_var",
            "oracle_quantile_loss",
            "estimated_quantile_loss",
            "exceedance_rate",
        )
        for column in numeric_columns:
            subset[column] = pd.to_numeric(subset[column], errors="raise")
            if not np.isfinite(subset[column].to_numpy()).all():
                raise ValueError(f"VaR measure column {column} must be finite")
        portfolios = _var_portfolios(subset, collapse_equivalent=False)
        methods = _var_methods(subset)
        observations = subset.set_index(["path_id", "origin"])
        confidence_sets = {}
        for portfolio, _ in portfolios:
            portfolio_rows = observations.loc[observations["portfolio"].eq(portfolio)]
            reference = None
            for method in methods:
                indices = portfolio_rows.loc[portfolio_rows["method"].eq(method)].index
                if reference is None:
                    reference = indices.sort_values()
                elif not reference.equals(indices.sort_values()):
                    raise ValueError(
                        "VaR measures require matched observations across models "
                        f"for {portfolio}"
                    )
            confidence_sets[portfolio] = _var_model_confidence_sets(
                portfolio_rows, float(confidence)
            )

        records: list[dict[str, Any]] = []
        for (method, portfolio), group in subset.groupby(
            ["method", "portfolio"], sort=False
        ):
            oracle_scores = group["oracle_quantile_loss"].to_numpy()
            estimated_vars = group["estimated_var"].to_numpy()
            oracle_vars = group["oracle_var"].to_numpy()
            relative_loss = (
                float("nan")
                if np.any(oracle_scores == 0.0)
                else relative_excess_quantile_loss(
                    group["estimated_quantile_loss"].to_numpy(), oracle_scores
                )
            )
            valid_log_domain = np.all(estimated_vars > 0.0) and np.all(
                oracle_vars > 0.0
            )
            records.append(
                {
                    "confidence": float(confidence),
                    "method": method,
                    "portfolio": portfolio,
                    "n_paths": group["path_id"].nunique(),
                    "relative_excess_quantile_loss": relative_loss,
                    "conditional_coverage_rmse": conditional_coverage_rmse(
                        group["exceedance_rate"].to_numpy(), float(confidence)
                    ),
                    "conditional_coverage_bias": conditional_coverage_bias(
                        group["exceedance_rate"].to_numpy(), float(confidence)
                    ),
                    "log_var_bias": (
                        log_var_bias(estimated_vars, oracle_vars)
                        if valid_log_domain
                        else float("nan")
                    ),
                    "log_var_rmse": (
                        log_var_rmse(estimated_vars, oracle_vars)
                        if valid_log_domain
                        else float("nan")
                    ),
                    **_var_bias_intervals(group, float(confidence)),
                    **{
                        f"{metric}_mcs_95": membership.get(method)
                        for metric, membership in confidence_sets[portfolio].items()
                    },
                }
            )
        all_records.extend(records)
        measures = pd.DataFrame.from_records(records).set_index(
            ["method", "portfolio"]
        )
        portfolio_columns = [key for key, _ in portfolios]
        expected_index = pd.MultiIndex.from_product(
            [methods, portfolio_columns], names=["method", "portfolio"]
        )
        if not expected_index.difference(measures.index).empty:
            raise ValueError("VaR measures require every model for every portfolio")

        short_labels = ("STR", "RR", "FLY", "CS", "SN-IDX", "SN-SN")
        portfolio_labels = []
        for portfolio, name in portfolios:
            short_label = next(
                (
                    short_labels[index]
                    for index, (pattern, _) in enumerate(_VAR_PORTFOLIO_PATTERNS)
                    if pattern.fullmatch(portfolio)
                ),
                name.replace("\n", " "),
            )
            portfolio_labels.append(_latex_escape(short_label))
        method_labels = [
            _latex_escape(_var_method_style(method, index)[0])
            for index, method in enumerate(methods)
        ]
        confidence_label = f"{float(confidence):.0%}".removesuffix("%")
        lines = [
            r"% Required package: \usepackage{booktabs}",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            (
                rf"\caption{{Total P\&L VaR comparison measures at "
                rf"{confidence_label}\%. Quantile loss is relative excess in percent. "
                r"Coverage measures are in basis points. Among non-CONTROL methods, "
                r"the lowest RMSE/loss and smallest absolute bias in each portfolio "
                r"are bold. $^{\dagger}$ marks every member of the 95\% Model "
                r"Confidence Set for each loss or RMSE row (at least two eligible "
                r"models). A superscript $^{*}$ marks a bias whose 95\% percentile "
                rf"bootstrap interval ({_VAR_MEASURE_BOOTSTRAP_REPETITIONS:,} "
                r"path resamples) excludes zero. Both markers require at least two paths. "
                r"-- denotes an undefined measure.}"
            ),
            rf"\label{{tab:var-{confidence_label}-measures}}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{ll" + "r" * len(methods) + "}",
            r"\toprule",
            "Portfolio & Measure & " + " & ".join(method_labels) + r" \\",
            r"\midrule",
        ]
        measure_rows = (
            (
                "relative_excess_quantile_loss",
                r"Relative excess quantile loss (\%)",
                False,
            ),
            ("conditional_coverage_rmse", r"Coverage RMSE (bp)", False),
            ("conditional_coverage_bias", r"Coverage bias (bp)", True),
            ("log_var_bias", r"Log VaR bias", True),
            ("log_var_rmse", r"Log VaR RMSE", False),
        )
        ranking_eligible = np.asarray(
            [method != "CONTROL" for method in methods], dtype=bool
        )
        for portfolio_index, ((portfolio, _), label) in enumerate(
            zip(portfolios, portfolio_labels, strict=True)
        ):
            for measure_index, (column, measure_label, is_bias) in enumerate(
                measure_rows
            ):
                values = np.asarray(
                    [measures.loc[(method, portfolio), column] for method in methods],
                    dtype=float,
                )
                objective = np.abs(values) if is_bias else values
                finite = np.isfinite(objective)
                eligible = finite & ranking_eligible
                best = (
                    float(np.min(objective[eligible])) if np.any(eligible) else None
                )
                cells = []
                for method, value, comparison in zip(
                    methods, values, objective, strict=True
                ):
                    if not np.isfinite(value):
                        cells.append(r"--")
                        continue
                    display_value = 0.0 if abs(value) < 0.5e-4 else value
                    formatted = f"{display_value:.4f}"
                    if (
                        best is not None
                        and method != "CONTROL"
                        and np.isclose(comparison, best, rtol=1e-12, atol=1e-12)
                    ):
                        formatted = r"\textbf{" + formatted + "}"
                    if is_bias:
                        row = measures.loc[(method, portfolio)]
                        if row[f"{column}_ci_low"] > 0 or row[f"{column}_ci_high"] < 0:
                            # Keep decimal points aligned in right-justified columns.
                            formatted += r"\rlap{$^{*}$}"
                    elif confidence_sets[portfolio][column].get(method):
                        formatted += r"\rlap{$^{\dagger}$}"
                    cells.append(formatted)
                row_label = label if measure_index == 0 else ""
                lines.append(
                    row_label
                    + " & "
                    + measure_label
                    + " & "
                    + " & ".join(cells)
                    + r" \\"
                )
            if portfolio_index < len(portfolios) - 1:
                lines.append(r"\addlinespace[5pt]")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
        destination = output / f"VaR_{confidence_label}_measures.tex"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text("\n".join(lines), encoding="utf-8")
        temporary.replace(destination)
    return pd.DataFrame.from_records(all_records)


def _plot_var_ratios(frame: pd.DataFrame, output: Path) -> None:
    """Write signed log-VaR-error figures with empirical path intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_style = {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    for component, component_frame in frame.groupby("pnl_component", sort=False):
        methods = _var_methods(component_frame)
        portfolios = _var_portfolios(component_frame)
        confidences = sorted(component_frame["confidence"].dropna().unique())
        if not methods or not portfolios or not confidences:
            log.warning("VaR plot skipped empty P&L component %s", component)
            continue
        invalid = int(_var_log_ratio(component_frame).isna().sum())
        if invalid:
            log.warning(
                "VaR ratio plot omitted %d row(s) with "
                "nonfinite or nonpositive oracle/estimated VaR for %s",
                invalid,
                component,
            )

        for confidence in confidences:
            confidence_frame = component_frame.loc[
                component_frame["confidence"].eq(confidence)
            ]
            path_log_errors: dict[tuple[str, str], np.ndarray] = {}
            summaries: dict[tuple[str, str], tuple[float, float, float]] = {}
            for portfolio, _ in portfolios:
                panel = confidence_frame.loc[
                    confidence_frame["portfolio"].eq(portfolio)
                ]
                for method in methods:
                    log_ratios = _var_path_log_ratios(
                        panel.loc[panel["method"].eq(method)]
                    ).to_numpy()
                    if log_ratios.size == 0:
                        continue
                    key = (portfolio, method)
                    path_log_errors[key] = log_ratios
                    summaries[key] = _var_log_error_interval(log_ratios)
            if not summaries:
                log.warning(
                    "VaR plot skipped %s at %s because it has no valid ratios",
                    component,
                    f"{confidence:.0%}",
                )
                continue
            with plt.rc_context(plot_style):
                columns = min(3, len(portfolios))
                rows = int(np.ceil(len(portfolios) / columns))
                figure, axes = plt.subplots(
                    rows,
                    columns,
                    figsize=(3.4 * columns, 2.8 * rows),
                    sharex=True,
                    sharey=True,
                    squeeze=False,
                )
                method_y = {method: index for index, method in enumerate(methods)}
                for column, (portfolio, portfolio_label) in enumerate(portfolios):
                    axis = axes.flat[column]
                    for method_index, method in enumerate(methods):
                        key = (portfolio, method)
                        if key not in summaries:
                            continue
                        label, color, marker = _var_method_style(
                            method, method_index
                        )
                        log_errors = path_log_errors[key]
                        y = method_y[method]
                        point_y = np.full(len(log_errors), y, dtype=float)
                        lower, upper = _VAR_LOG_ERROR_BOUNDS
                        span = upper - lower
                        lower_inset = lower + 0.015 * span
                        upper_inset = upper - 0.015 * span
                        visible = (log_errors >= lower) & (log_errors <= upper)
                        axis.scatter(
                            log_errors[visible],
                            point_y[visible],
                            s=8,
                            marker="o",
                            color=color,
                            alpha=0.28,
                            edgecolor="none",
                            zorder=2,
                        )
                        below = log_errors < lower
                        if np.any(below):
                            axis.scatter(
                                np.full(np.count_nonzero(below), lower_inset),
                                point_y[below],
                                s=12,
                                marker="<",
                                color=color,
                                alpha=0.5,
                                edgecolor="none",
                                zorder=2,
                            )
                        above = log_errors > upper
                        if np.any(above):
                            axis.scatter(
                                np.full(np.count_nonzero(above), upper_inset),
                                point_y[above],
                                s=12,
                                marker=">",
                                color=color,
                                alpha=0.5,
                                edgecolor="none",
                                zorder=2,
                            )
                        estimate, low, high = summaries[key]
                        axis.plot(
                            [np.clip(low, lower, upper), np.clip(high, lower, upper)],
                            [y, y],
                            color=color,
                            linewidth=1.6,
                            zorder=3,
                        )
                        estimate_marker = marker
                        estimate_x = estimate
                        if estimate < lower:
                            estimate_marker = "<"
                            estimate_x = lower_inset
                        elif estimate > upper:
                            estimate_marker = ">"
                            estimate_x = upper_inset
                        axis.scatter(
                            estimate_x,
                            y,
                            s=28,
                            marker=estimate_marker,
                            color=color,
                            edgecolor="#222222",
                            linewidth=0.35,
                            zorder=4,
                            label=label,
                        )
                    axis.axvline(0.0, color="#333333", linewidth=0.75)
                    axis.set_xlim(_VAR_LOG_ERROR_BOUNDS)
                    axis.set_xticks(
                        _VAR_LOG_ERROR_TICKS,
                        [f"{value:.2f}" for value in _VAR_LOG_ERROR_TICKS],
                    )
                    axis.minorticks_off()
                    axis.grid(axis="x")
                    axis.set_yticks(range(len(methods)))
                    if column % columns == 0:
                        axis.set_yticklabels(
                            [
                                _var_method_style(method, index)[0]
                                for index, method in enumerate(methods)
                            ]
                        )
                        axis.set_ylabel(f"{confidence:.0%} VaR")
                    else:
                        axis.tick_params(axis="y", labelleft=False)
                    axis.set_ylim(len(methods) - 0.5, -0.5)
                    axis.set_title(portfolio_label)
                for axis in axes.flat[len(portfolios) :]:
                    axis.set_visible(False)
                component_label = _VAR_COMPONENT_LABELS.get(
                    str(component), str(component).replace("_", " ").title()
                )
                figure.suptitle(
                    f"{component_label} P&L VaR {confidence:.0%}",
                    y=0.985,
                    fontsize=10,
                )
                figure.supxlabel(
                    "Log error: log(Estimated VaR / True VaR); "
                    "bars: empirical path 10th--90th percentiles",
                    y=0.015,
                )
                figure.tight_layout(
                    rect=(0.015, 0.055, 0.995, 0.91), w_pad=0.8
                )
                confidence_label = f"{confidence:.0%}".removesuffix("%")
                stem = output / (
                    f"var_{component}_{confidence_label}_estimated_true_ratio"
                )
                figure.savefig(
                    stem.with_suffix(".png"), dpi=400, bbox_inches="tight"
                )
                figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
                plt.close(figure)


def _plot_results(frame: pd.DataFrame, output: Path, experiment: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if experiment == "var":
        _plot_var_ratios(frame, output)
        return

    metrics = [("sliced_w2", "Joint sliced W2")] + (
        [("mmd", "Joint RBF MMD")] if "mmd" in frame else []
    )
    distribution_titles = {
        "joint_iv": "Joint IV only",
    }
    for filename, plot_frame in [("wasserstein", frame)]:
        # Each simulation contributes exactly one terminal estimate.
        groups = list(
            plot_frame.groupby(
                "distribution" if "distribution" in plot_frame else "asset",
                sort=False,
            )
        )
        figure, axes = plt.subplots(
            len(metrics),
            len(groups),
            figsize=(5 * len(groups), 4 * len(metrics)),
            squeeze=False,
        )
        for metric_axes, (value, ylabel) in zip(axes, metrics, strict=True):
            for axis, (label, subset) in zip(metric_axes, groups, strict=True):
                subset = subset.copy()
                subset["comparison"] = subset["method"]
                means = (
                    subset.groupby(["path_id", "comparison"])[value]
                    .mean()
                    .unstack("comparison")
                )
                ordered_methods = _distribution_methods(means.columns.astype(str))
                means = means.reindex(columns=ordered_methods)
                axis.boxplot(
                    [means[name].dropna() for name in means],
                    tick_labels=[
                        _distribution_method_style(name, index)[0]
                        for index, name in enumerate(means)
                    ],
                    showfliers=False,
                )
                for index, name in enumerate(means):
                    observations = means[name].dropna().to_numpy()
                    _, color, _ = _distribution_method_style(name, index)
                    axis.scatter(
                        np.full(len(observations), index + 1, dtype=float),
                        observations,
                        s=8,
                        marker="o",
                        color=color,
                        alpha=0.28,
                        edgecolor="none",
                        zorder=3,
                    )
                axis.tick_params(axis="x", labelrotation=25)
                axis.set(
                    title=distribution_titles.get(label, str(label)),
                    ylabel=ylabel,
                )
                axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(output / f"{filename}.png", dpi=150)
        plt.close(figure)
def parse_arguments(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse explicit/CLI options, excluding Jupyter's launcher connection file."""
    if argv is None and Path(sys.argv[0]).stem in {"ipykernel_launcher", "ipykernel"}:
        kernel = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        kernel.add_argument("-f", "--f", "--connection-file")
        _, argv = kernel.parse_known_args()
    return parser.parse_args(argv)


def main(experiment: str, argv: Sequence[str] | None = None) -> None:
    """Run one or both analyses, optionally with smoke-test budgets."""
    if experiment not in {"var", "wasserstein", "both"}:
        raise ValueError("experiment must be 'var', 'wasserstein' or 'both'")
    parser = argparse.ArgumentParser(description=f"VGSI {experiment} experiment")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one path/origin and tiny training/Monte Carlo budgets",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="force model fitting in a new timestamped run subfolder",
    )
    arguments = parse_arguments(parser, argv)
    configure_logging()
    config = load_config(arguments.config, smoke=arguments.smoke)
    output = (
        run_experiments(config, retrain=arguments.retrain)
        if experiment == "both"
        else run_experiment(config, experiment, retrain=arguments.retrain)
    )
    label = "VaR and Wasserstein" if experiment == "both" else experiment
    print(f"Saved {label} outputs to {output}")

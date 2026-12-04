"""Check VGSI innovation transport against the terminal oracle and raw FHS."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, rankdata, wasserstein_distance

from src.data.vgsi import load_vgsi_simulation, path_shocks
from src.risk.challengers import PCAHistoricalSimulation
from src.risk.experiments import (
    DEFAULT_CONFIG,
    _chronological_split_sizes,
    _experiment_features,
    _proxy_hidden_iv,
    load_config,
    oracle_continuation,
)
from src.risk.vgsi_innovation_transport import (
    transport_vgsi_spot_innovations,
    transport_vgsi_spot_scenarios,
)


def _scenario_rows(available: int, requested: int | None) -> np.ndarray:
    if requested is None or requested >= available:
        return np.arange(available)
    if requested < 2:
        raise ValueError("scenario count must be at least two")
    return np.rint(np.linspace(0, available - 1, requested)).astype(int)


def _cross_correlation(
    factors: np.ndarray, spots: np.ndarray, *, rank: bool = False
) -> np.ndarray:
    left = np.asarray(factors, dtype=float)
    right = np.asarray(spots, dtype=float)
    if rank:
        left = np.apply_along_axis(rankdata, 0, left)
        right = np.apply_along_axis(rankdata, 0, right)
    joined = np.column_stack((left, right))
    correlation = np.corrcoef(joined, rowvar=False)
    return correlation[: left.shape[1], left.shape[1] :]


def _correlation_summary(
    factors: np.ndarray,
    historical: np.ndarray,
    transported: np.ndarray,
    fhs: np.ndarray,
) -> None:
    generator = np.random.default_rng(20261202)
    shuffled = transported[generator.permutation(len(transported))]
    for rank, label in ((False, "Pearson"), (True, "Spearman")):
        reference = _cross_correlation(factors, historical, rank=rank)
        print(f"\n{label} IV-factor/spot dependence")
        print("method       corr_RMS   RMSE_vs_historical")
        for name, values in (
            ("historical", historical),
            ("transport", transported),
            ("raw_FHS", fhs),
            ("shuffled", shuffled),
        ):
            correlation = _cross_correlation(factors, values, rank=rank)
            rms = np.sqrt(np.mean(correlation**2))
            error = np.sqrt(np.mean((correlation - reference) ** 2))
            print(f"{name:12s} {rms:9.5f} {error:20.5f}")


def _marginal_summary(
    oracle: np.ndarray, transported: np.ndarray, fhs: np.ndarray
) -> None:
    quantiles = np.array([0.01, 0.05, 0.50, 0.95, 0.99])
    print("\nTerminal-P marginal comparison to independent oracle draws")
    print("method   asset   W1/oracle_sd       KS   qRMSE/oracle_sd")
    aggregate: dict[str, list[tuple[float, float, float]]] = {
        "transport": [],
        "raw_FHS": [],
    }
    for method, scenarios in (("transport", transported), ("raw_FHS", fhs)):
        for asset in range(oracle.shape[1]):
            scale = np.std(oracle[:, asset])
            w1 = wasserstein_distance(oracle[:, asset], scenarios[:, asset]) / scale
            ks = ks_2samp(oracle[:, asset], scenarios[:, asset]).statistic
            qrmse = np.sqrt(
                np.mean(
                    (
                        np.quantile(oracle[:, asset], quantiles)
                        - np.quantile(scenarios[:, asset], quantiles)
                    )
                    ** 2
                )
            ) / scale
            aggregate[method].append((w1, ks, qrmse))
            label = "IDX" if asset == 0 else f"SN{asset}"
            print(f"{method:8s} {label:5s} {w1:14.5f} {ks:8.5f} {qrmse:18.5f}")
    print("\nCross-asset mean")
    for method, metrics in aggregate.items():
        mean = np.mean(metrics, axis=0)
        print(
            f"{method:8s} W1/sd={mean[0]:.5f}, KS={mean[1]:.5f}, "
            f"qRMSE/sd={mean[2]:.5f}"
        )


def run_smoke(
    config_file: str | Path,
    *,
    path_id: int,
    scenario_count: int | None,
    oracle_seed: int,
) -> None:
    """Run exact-recovery, marginal, and dependence checks for one VGSI path."""
    config = load_config(config_file)
    simulation = load_vgsi_simulation(config["data_directory"], path_id)
    training = simulation.training
    testing = simulation.testing
    if testing.gaussian_iid is None or testing.vg_clock_uniform is None:
        raise ValueError("testing archive does not contain the transport primitives")

    engine = testing.engine_config()
    historical_transport = transport_vgsi_spot_innovations(
        engine,
        testing.states[:-1],
        testing.gaussian_iid,
        testing.vg_clock_uniform,
    )
    historical_returns = path_shocks(testing)[..., -1]
    maximum_error = float(np.max(np.abs(historical_transport - historical_returns)))
    print(
        f"path_{path_id:03d}: exact historical return round-trip "
        f"max_abs_error={maximum_error:.3e}"
    )
    if maximum_error > 1e-11:
        raise RuntimeError("stored innovations do not exactly reconstruct spot returns")

    transported = transport_vgsi_spot_scenarios(testing)
    raw, _ = _experiment_features(
        training,
        config["rv_windows"],
        config["hvae"]["volatility_condition"],
        config["hvae"]["ewma_decay"],
    )
    train_size, validation_size = _chronological_split_sizes(
        len(raw.x), config["validation_fraction"]
    )
    required = train_size + validation_size
    proxy_training = _proxy_hidden_iv(raw.x, 0)
    proxy_testing = _proxy_hidden_iv(path_shocks(testing), 0)
    fhs_model = PCAHistoricalSimulation(
        config["pca"]["n_components"], decay=config["pca"]["ewma_decay"]
    ).fit(proxy_training[:train_size])
    fhs_pool = fhs_model.scenario_pool(
        proxy_training[train_size:required], proxy_testing
    )

    rows = _scenario_rows(len(transported), scenario_count)
    transported = transported[rows]
    fhs_spots = fhs_pool.shocks[rows, :, -1]
    historical_returns = historical_returns[rows]
    factors = fhs_pool.score_residuals[
        rows, : config["pca"]["n_components"]
    ]
    continuation = oracle_continuation(
        testing,
        len(testing.times) - 1,
        len(rows),
        oracle_seed,
    )
    oracle = np.column_stack(
        (continuation.index_log_return, continuation.name_log_return)
    )
    _marginal_summary(oracle, transported, fhs_spots)
    _correlation_summary(
        factors, historical_returns, transported, fhs_spots
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--path-id", type=int, default=0)
    parser.add_argument(
        "--scenario-count",
        type=int,
        default=None,
        help="deterministic subset size; default uses all archived transitions",
    )
    parser.add_argument("--oracle-seed", type=int, default=20261202)
    arguments = parser.parse_args()
    run_smoke(
        arguments.config,
        path_id=arguments.path_id,
        scenario_count=arguments.scenario_count,
        oracle_seed=arguments.oracle_seed,
    )


if __name__ == "__main__":
    main()

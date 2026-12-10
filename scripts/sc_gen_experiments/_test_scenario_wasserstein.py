"""Report joint-distribution diagnostics used by the combined scenario runner.

Run both analyses with
``python -m scripts.sc_gen_experiments.test_scenario_experiments``.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.risk.experiments import (
    RunLayout,
    configure_logging,
    load_config,
    parse_arguments,
    run_experiment,
    summarize_results,
)


def main(argv: Sequence[str] | None = None) -> None:
    """Summarize IV-only distances, including DGP sampling error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="check execution with tiny budgets"
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="force model fitting in a new timestamped run subfolder",
    )
    arguments = parse_arguments(parser, argv)
    configure_logging()
    config = load_config(smoke=arguments.smoke)
    if arguments.smoke:
        config["path_ids"] = (config.get("path_ids") or [0])[:1]
        config["forecast_count"] = 1
    output = run_experiment(config, "wasserstein", retrain=arguments.retrain)
    report(output)


def report(output: Path) -> None:
    """Print the saved Wasserstein experiment tables and diagnostics."""
    layout = RunLayout(output)
    results = pd.read_csv(layout.data / "wasserstein.csv")
    summary = summarize_results(results, "wasserstein")
    print("joint_iv: multivariate IV changes only.")
    print("dgp: independent true-DGP draws versus the shared true-DGP reference.")
    for metric in ("sliced_w2", "mmd"):
        if metric not in results:
            continue
        per_simulation = results.pivot(
            index=[column for column in ("path_id", "origin", "distribution") if column in results],
            columns="method",
            values=metric,
        ).rename_axis(columns=None)
        print(
            f"\nJoint index/name {metric} at the terminal test state "
            f"({results['path_id'].nunique() if 'path_id' in results else 1} simulations):"
        )
        print(per_simulation.to_string(float_format=lambda value: f"{value:.6g}"))
    print("\nPer-simulation distance summary by joint distribution:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    arbitrage_summary = layout.data / "wasserstein_arbitrage_summary.csv"
    if arbitrage_summary.exists():
        by_asset = pd.read_csv(arbitrage_summary)
        by_asset["surface_violation_percent"] = 100 * by_asset["surface_violation_rate"]
        print("\nStatic arbitrage by asset and method (Cohen-Reisinger-Wang, native grid):")
        print(
            by_asset[
                [
                    "asset",
                    "method",
                    "n_origins",
                    "scenario_count",
                    "surface_violation_percent",
                    "mean_penalty",
                ]
            ].to_string(index=False, float_format=lambda value: f"{value:.6g}")
        )
        print(
            "dgp_reference: shared DGP reference draws. Penalties use normalized residuals."
        )
    print(f"Saved outputs to {output}")


if __name__ == "__main__":
    main()

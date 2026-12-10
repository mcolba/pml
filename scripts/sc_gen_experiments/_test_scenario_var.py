"""Report the terminal VaR comparison used by the combined scenario runner.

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
    """Fit each paired simulation and compare VaR once at its test endpoint."""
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
    output = run_experiment(config, "var", retrain=arguments.retrain)
    report(output)


def report(output: Path) -> None:
    """Print the saved VaR experiment tables and diagnostics."""
    layout = RunLayout(output)
    results = pd.read_csv(layout.data / "var.csv")
    if "pnl_component" not in results:
        # Keep the reporting example readable for legacy/custom result fixtures.
        results["pnl_component"] = "total"
    summary = summarize_results(results, "var")
    simulations = results["path_id"].nunique() if "path_id" in results else 1
    for component, component_results in results.groupby(
        "pnl_component", sort=False
    ):
        index = [
            column
            for column in ("path_id", "origin", "portfolio", "confidence")
            if column in component_results
        ]
        per_simulation = component_results.pivot(
            index=index, columns="method", values="error"
        ).rename_axis(columns=None)
        per_simulation.insert(
            0,
            "oracle_var",
            component_results.groupby(index)["oracle_var"].first(),
        )
        print(
            f"\n{component} terminal VaR error by simulation "
            f"(estimate minus oracle; {simulations} simulations):"
        )
        print(per_simulation.to_string(float_format=lambda value: f"{value:.6g}"))
    arbitrage_columns = [column for column in results if column.startswith("arbitrage_")]
    if arbitrage_columns:
        keys = [column for column in ("path_id", "origin", "method") if column in results]
        arbitrage = results[keys + arbitrage_columns].drop_duplicates(subset=keys)
        print("\nArbitrage diagnostics by simulation and method (all assets pooled):")
        print(
            arbitrage.sort_values(keys).to_string(
                index=False, float_format=lambda value: f"{value:.6g}"
            )
        )
    for component, component_summary in summary.groupby(
        "pnl_component", sort=False
    ):
        print(
            f"\n{component} per-simulation summary "
            "(MAE is the single terminal absolute error):"
        )
        print(
            component_summary.to_string(
                index=False, float_format=lambda value: f"{value:.6g}"
            )
        )
    arbitrage_summary = layout.data / "arbitrage_summary.csv"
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
                    "std_penalty",
                    "median_penalty",
                ]
            ].to_string(index=False, float_format=lambda value: f"{value:.6g}")
        )
        print(
            "true-DGP IV surfaces are generated for VaR valuation but omitted "
            "from this generated-surface diagnostic. "
            "Penalties use normalized constraint residuals."
        )
    figure_names = [
        f"var_{component}_{confidence}_estimated_true_ratio.png"
        for component in ("total", "iv_related")
        for confidence in (95, 99)
    ]
    print(
        f"Saved combined results to {layout.data / 'var.csv'}; component tables are "
        "var_total.csv, var_iv_related.csv, var_total_summary.csv and "
        f"var_iv_related_summary.csv. Multiplicative-error figures in "
        f"{layout.figures}: " + ", ".join(figure_names)
    )


if __name__ == "__main__":
    main()

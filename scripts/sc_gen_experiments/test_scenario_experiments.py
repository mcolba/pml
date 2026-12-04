"""Train each path model once, then report VaR and distribution diagnostics.

Run with ``python -m scripts.sc_gen_experiments.test_scenario_experiments``.
"""

import argparse
from collections.abc import Sequence

from scripts.sc_gen_experiments._test_scenario_var import report as report_var
from scripts.sc_gen_experiments._test_scenario_wasserstein import (
    report as report_wasserstein,
)
from src.risk.experiments import (
    configure_logging,
    load_config,
    parse_arguments,
    run_experiments,
)


def main(argv: Sequence[str] | None = None) -> None:
    """Run both analyses in one timestamped directory with shared checkpoints."""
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
    output = run_experiments(config, retrain=arguments.retrain)
    report_wasserstein(output)
    report_var(output)


if __name__ == "__main__":
    main()

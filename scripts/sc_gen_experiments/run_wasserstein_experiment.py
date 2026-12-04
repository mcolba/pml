"""Run with python -m scripts.sc_gen_experiments.run_wasserstein_experiment [--smoke]."""

from src.risk.experiments import main

if __name__ == "__main__":
    main("wasserstein")

"""Run the 4-approach controlled research evaluation and export CSV/JSON reports."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.experiment_runner import run_controlled_experiment


def main():
    parser = argparse.ArgumentParser(description="Run Self-Retraining Vision Agent research benchmark")
    parser.add_argument("--name", default="Controlled Drift Adaptation Study")
    parser.add_argument("--drift-type", default="combined")
    parser.add_argument("--intensities", nargs="+", type=float, default=[0.4, 0.7])
    parser.add_argument("--budget", type=float, default=0.10)
    parser.add_argument("--pool-size", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    res = run_controlled_experiment(
        name=args.name,
        drift_type=args.drift_type,
        drift_intensities=args.intensities,
        labeling_budget=args.budget,
        pool_size=args.pool_size,
        retrain_epochs=args.epochs,
        background=False,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

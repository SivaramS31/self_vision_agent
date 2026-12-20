"""CLI tool to generate a reproducible drifted image batch and measure baseline degradation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.routes_drift import simulate_drift
from app.schemas import DriftSimulateRequest


def main():
    parser = argparse.ArgumentParser(description="Generate a drifted dataset batch")
    parser.add_argument("--type", default="combined", dest="drift_type")
    parser.add_argument("--intensity", type=float, default=0.65)
    parser.add_argument("--affected-ratio", type=float, default=1.0)
    parser.add_argument("--num-samples", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = simulate_drift(
        DriftSimulateRequest(
            drift_type=args.drift_type,
            intensity=args.intensity,
            affected_ratio=args.affected_ratio,
            num_samples=args.num_samples,
            seed=args.seed,
        )
    )
    print(json.dumps(res["data"], indent=2))


if __name__ == "__main__":
    main()

"""Train and deploy the initial ResNet18 baseline model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.orchestrator import get_orchestrator


def main():
    parser = argparse.ArgumentParser(description="Train initial ResNet18 baseline classifier")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--no-deploy", action="store_true")
    args = parser.parse_args()

    orch = get_orchestrator()
    res = orch.retrainer.start_initial_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_train_samples=args.max_train,
        max_val_samples=args.max_val,
        prepare_data_if_missing=True,
        background=False,
    )
    if not args.no_deploy and res.get("model_version"):
        orch.deployer.deploy_version(
            res["model_version"],
            triggered_by="cli_initial_training",
            reasons=["Initial baseline model deployment."],
        )
        orch.transition("MONITORING", f"Baseline {res['model_version']} deployed.", allow_any=True)
    print(
        json.dumps(
            {
                "run_id": res["run_id"],
                "model_version": res["model_version"],
                "orig_test_accuracy": res["orig_eval"]["accuracy"],
                "drift_test_accuracy": res["drift_eval"]["accuracy"],
                "orig_latency_ms": res["orig_eval"]["avg_latency_ms"],
                "duration_sec": res["duration_sec"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

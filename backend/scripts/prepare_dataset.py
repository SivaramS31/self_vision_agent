"""Prepare strictly disjoint CIFAR-10 splits and lock test-set anti-leakage hashes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.dataset_registry import prepare_cifar10_splits


def main():
    parser = argparse.ArgumentParser(description="Prepare CIFAR-10 splits for Self-Retraining Vision Agent")
    parser.add_argument("--force", action="store_true", help="Re-create splits even if they already exist")
    args = parser.parse_args()
    meta = prepare_cifar10_splits(force=args.force)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

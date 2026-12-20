from __future__ import annotations

import csv
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..config import get_settings, resolve_device
from ..database import get_db, to_json, utc_now
from ..agents.active_learning_agent import select_informative_indices
from .dataset_registry import (
    ArrayImageDataset,
    get_class_names,
    get_eval_transform,
    get_train_transform,
    is_dataset_prepared,
    load_split,
    prepare_cifar10_splits,
)
from .drift_simulator import apply_drift_to_array
from .model_factory import load_checkpoint
from .training import evaluate_model_on_dataset, predict_dataset, train_model


def _clone_model(weights_path: Path, device: str):
    model, _ = load_checkpoint(weights_path, device=device)
    return model


def _build_combined_subset(
    orig_imgs: np.ndarray,
    orig_lbls: np.ndarray,
    new_imgs: np.ndarray,
    new_lbls: np.ndarray,
    replay_count: int,
    seed: int = 42,
) -> ArrayImageDataset:
    rng = np.random.default_rng(seed)
    n_rep = min(replay_count, len(orig_imgs))
    rep_idx = rng.choice(len(orig_imgs), size=n_rep, replace=False)
    rep_x = orig_imgs[rep_idx]
    rep_y = orig_lbls[rep_idx]

    if len(new_imgs) > 0:
        # Mild balanced weighting so small AL subsets meaningfully influence gradient updates
        repeat = min(6, max(1, int(round((0.35 * len(rep_x)) / max(len(new_imgs), 1)))))
        new_x = np.concatenate([new_imgs] * repeat, axis=0)
        new_y = np.concatenate([new_lbls] * repeat, axis=0)
        x = np.concatenate([rep_x, new_x], axis=0)
        y = np.concatenate([rep_y, new_y], axis=0)
    else:
        x, y = rep_x, rep_y
    return ArrayImageDataset(x, y, transform=get_train_transform(get_settings().image_size, augment=True))


def run_controlled_experiment(
    name: str = "Drift Adaptation Benchmark",
    drift_type: str = "combined",
    drift_intensities: Optional[List[float]] = None,
    labeling_budget: float = 0.10,
    pool_size: int = 600,
    retrain_epochs: int = 3,
    background: bool = True,
) -> Dict[str, Any]:
    """Runs the 4-approach controlled research experiment using REAL PyTorch models & data.

    Approaches compared on identical baseline checkpoint, fixed test sets, and drift scenarios:
      1. Static model (no retraining)
      2. Periodic retraining (all labeled samples from drifted pool)
      3. Uncertainty-based Active Learning + retraining (budget-constrained)
      4. Proposed Autonomous Self-Retraining Vision Agent (drift detection + hybrid AL + replay + safe deployment gate)
    """
    db = get_db()
    settings = get_settings()
    device = resolve_device(settings.device)
    intensities = drift_intensities or [0.4, 0.7]

    base_row = db.fetch_one(
        "SELECT version, weights_path FROM model_versions WHERE role = 'baseline' ORDER BY id ASC LIMIT 1"
    )
    if not base_row:
        base_row = db.fetch_one("SELECT version, weights_path FROM model_versions ORDER BY id ASC LIMIT 1")
    if not base_row:
        raise RuntimeError("Train an initial baseline model before running research experiments.")

    exp_id = f"exp-{uuid.uuid4().hex[:8]}"
    cfg = {
        "baseline_version": base_row["version"],
        "drift_type": drift_type,
        "drift_intensities": intensities,
        "labeling_budget": labeling_budget,
        "pool_size": pool_size,
        "retrain_epochs": retrain_epochs,
        "device": device,
        "seed": settings.random_seed,
    }
    db.execute(
        """
        INSERT INTO experiment_records (
            experiment_id, name, status, drift_type, drift_intensities_json,
            labeling_budget, config_json, results_json, started_at
        ) VALUES (?, ?, 'running', ?, ?, ?, ?, '[]', ?)
        """,
        (exp_id, name, drift_type, to_json(intensities), labeling_budget, to_json(cfg), utc_now()),
    )

    def _worker():
        try:
            if not is_dataset_prepared():
                prepare_cifar10_splits()
            class_names = get_class_names()
            runtime_cfg = db.get_runtime_config()
            base_weights = Path(base_row["weights_path"])

            orig_train_imgs, orig_train_lbls = load_split("original_train")
            val_imgs, val_lbls = load_split("original_val", max_samples=600, seed=settings.random_seed)
            pool_clean_imgs, pool_clean_lbls = load_split("incoming_pool", max_samples=pool_size, seed=settings.random_seed)
            ot_imgs, ot_lbls = load_split("fixed_original_test", max_samples=1000, seed=settings.random_seed)
            dt_clean_imgs, dt_clean_lbls = load_split("fixed_drifted_test_clean", max_samples=1000, seed=settings.random_seed)

            orig_test_ds = ArrayImageDataset(ot_imgs, ot_lbls, transform=get_eval_transform(settings.image_size))
            val_ds = ArrayImageDataset(val_imgs, val_lbls, transform=get_eval_transform(settings.image_size))

            # Evaluate baseline once on clean original test set
            base_model = _clone_model(base_weights, device)
            base_orig_eval = evaluate_model_on_dataset(base_model, orig_test_ds, class_names, device=device)
            acc_before_drift = base_orig_eval["accuracy"]

            all_results: List[Dict[str, Any]] = []
            replay_count = min(1500, len(orig_train_imgs))

            for intensity in intensities:
                # Reproducible drifted pool and drifted evaluation test set at this intensity
                drifted_pool_x, _ = apply_drift_to_array(
                    pool_clean_imgs, drift_type=drift_type, intensity=intensity, affected_ratio=1.0, seed=settings.random_seed + int(intensity * 100)
                )
                drifted_test_x, _ = apply_drift_to_array(
                    dt_clean_imgs, drift_type=drift_type, intensity=intensity, affected_ratio=1.0, seed=settings.random_seed + 500 + int(intensity * 100)
                )
                drift_test_ds = ArrayImageDataset(drifted_test_x, dt_clean_lbls, transform=get_eval_transform(settings.image_size))
                pool_ds = ArrayImageDataset(drifted_pool_x, pool_clean_lbls, transform=get_eval_transform(settings.image_size))

                # Baseline inference on drifted test & pool (shared across strategies)
                base_model = _clone_model(base_weights, device)
                base_drift_eval = evaluate_model_on_dataset(base_model, drift_test_ds, class_names, device=device)
                acc_after_drift = base_drift_eval["accuracy"]
                pool_out = predict_dataset(base_model, pool_ds, device=device, return_embeddings=True)

                # --- Approach 1: Static Model ---
                all_results.append(
                    {
                        "approach": "Static Model",
                        "drift_type": drift_type,
                        "drift_intensity": intensity,
                        "accuracy_before_drift": acc_before_drift,
                        "accuracy_after_drift": acc_after_drift,
                        "original_accuracy": acc_before_drift,
                        "drifted_accuracy": acc_after_drift,
                        "accuracy_recovery": 0.0,
                        "catastrophic_forgetting": 0.0,
                        "labeled_samples": 0,
                        "labeling_budget_pct": 0.0,
                        "retraining_cycles": 0,
                        "retraining_time_sec": 0.0,
                        "inference_latency_ms": base_orig_eval["avg_latency_ms"],
                        "update_accepted": False,
                        "rejected_updates": 0,
                        "original_retention_pct": 100.0,
                    }
                )

                # --- Approach 2: Periodic Retraining (all labeled pool samples) ---
                m2 = _clone_model(base_weights, device)
                ds2 = _build_combined_subset(orig_train_imgs, orig_train_lbls, drifted_pool_x, pool_clean_lbls, replay_count=replay_count, seed=settings.random_seed)
                t2 = train_model(m2, ds2, val_ds, device=device, epochs=retrain_epochs, batch_size=64, learning_rate=2.5e-4)
                e2_orig = evaluate_model_on_dataset(m2, orig_test_ds, class_names, device=device)
                e2_drift = evaluate_model_on_dataset(m2, drift_test_ds, class_names, device=device)
                drop_gap = max(acc_before_drift - acc_after_drift, 1e-6)
                all_results.append(
                    {
                        "approach": "Periodic Retraining (Full Labels)",
                        "drift_type": drift_type,
                        "drift_intensity": intensity,
                        "accuracy_before_drift": acc_before_drift,
                        "accuracy_after_drift": acc_after_drift,
                        "original_accuracy": e2_orig["accuracy"],
                        "drifted_accuracy": e2_drift["accuracy"],
                        "accuracy_recovery": round((e2_drift["accuracy"] - acc_after_drift) / drop_gap, 4),
                        "catastrophic_forgetting": round(max(0.0, acc_before_drift - e2_orig["accuracy"]), 4),
                        "labeled_samples": int(len(drifted_pool_x)),
                        "labeling_budget_pct": 100.0,
                        "retraining_cycles": 1,
                        "retraining_time_sec": t2["duration_sec"],
                        "inference_latency_ms": e2_orig["avg_latency_ms"],
                        "update_accepted": True,
                        "rejected_updates": 0,
                        "original_retention_pct": round((e2_orig["accuracy"] / max(acc_before_drift, 1e-6)) * 100.0, 2),
                    }
                )

                # --- Approach 3: Uncertainty Active Learning + Retraining ---
                budget_n = max(10, int(round(len(drifted_pool_x) * labeling_budget)))
                al_idxs, _ = select_informative_indices(pool_out["probs"], None, budget_count=budget_n, strategy="entropy")
                m3 = _clone_model(base_weights, device)
                ds3 = _build_combined_subset(orig_train_imgs, orig_train_lbls, drifted_pool_x[al_idxs], pool_clean_lbls[al_idxs], replay_count=replay_count, seed=settings.random_seed)
                t3 = train_model(m3, ds3, val_ds, device=device, epochs=retrain_epochs, batch_size=64, learning_rate=2.5e-4)
                e3_orig = evaluate_model_on_dataset(m3, orig_test_ds, class_names, device=device)
                e3_drift = evaluate_model_on_dataset(m3, drift_test_ds, class_names, device=device)
                all_results.append(
                    {
                        "approach": "Active Learning + Retraining",
                        "drift_type": drift_type,
                        "drift_intensity": intensity,
                        "accuracy_before_drift": acc_before_drift,
                        "accuracy_after_drift": acc_after_drift,
                        "original_accuracy": e3_orig["accuracy"],
                        "drifted_accuracy": e3_drift["accuracy"],
                        "accuracy_recovery": round((e3_drift["accuracy"] - acc_after_drift) / drop_gap, 4),
                        "catastrophic_forgetting": round(max(0.0, acc_before_drift - e3_orig["accuracy"]), 4),
                        "labeled_samples": int(len(al_idxs)),
                        "labeling_budget_pct": round(labeling_budget * 100.0, 1),
                        "retraining_cycles": 1,
                        "retraining_time_sec": t3["duration_sec"],
                        "inference_latency_ms": e3_orig["avg_latency_ms"],
                        "update_accepted": True,
                        "rejected_updates": 0,
                        "original_retention_pct": round((e3_orig["accuracy"] / max(acc_before_drift, 1e-6)) * 100.0, 2),
                    }
                )

                # --- Approach 4: Proposed Self-Retraining Vision Agent (hybrid AL + diversity + safe policy gate) ---
                hyb_idxs, _ = select_informative_indices(pool_out["probs"], pool_out["embeddings"], budget_count=budget_n, strategy="hybrid")
                m4 = _clone_model(base_weights, device)
                ds4 = _build_combined_subset(orig_train_imgs, orig_train_lbls, drifted_pool_x[hyb_idxs], pool_clean_lbls[hyb_idxs], replay_count=replay_count, seed=settings.random_seed)
                t4 = train_model(m4, ds4, val_ds, device=device, epochs=retrain_epochs, batch_size=64, learning_rate=2.0e-4)
                e4_orig = evaluate_model_on_dataset(m4, orig_test_ds, class_names, device=device)
                e4_drift = evaluate_model_on_dataset(m4, drift_test_ds, class_names, device=device)

                # Apply real safe deployment acceptance policy
                drift_gain = e4_drift["accuracy"] - acc_after_drift
                orig_drop = acc_before_drift - e4_orig["accuracy"]
                accepted = (
                    drift_gain >= float(runtime_cfg["min_drift_improvement"])
                    and orig_drop <= float(runtime_cfg["max_original_accuracy_drop"])
                )
                deployed_orig = e4_orig["accuracy"] if accepted else acc_before_drift
                deployed_drift = e4_drift["accuracy"] if accepted else acc_after_drift

                all_results.append(
                    {
                        "approach": "Proposed Self-Retraining Agent",
                        "drift_type": drift_type,
                        "drift_intensity": intensity,
                        "accuracy_before_drift": acc_before_drift,
                        "accuracy_after_drift": acc_after_drift,
                        "original_accuracy": deployed_orig,
                        "drifted_accuracy": deployed_drift,
                        "candidate_original_accuracy": e4_orig["accuracy"],
                        "candidate_drifted_accuracy": e4_drift["accuracy"],
                        "accuracy_recovery": round((deployed_drift - acc_after_drift) / drop_gap, 4),
                        "catastrophic_forgetting": round(max(0.0, acc_before_drift - deployed_orig), 4),
                        "labeled_samples": int(len(hyb_idxs)),
                        "labeling_budget_pct": round(labeling_budget * 100.0, 1),
                        "retraining_cycles": 1,
                        "retraining_time_sec": t4["duration_sec"],
                        "inference_latency_ms": e4_orig["avg_latency_ms"],
                        "update_accepted": bool(accepted),
                        "rejected_updates": 0 if accepted else 1,
                        "original_retention_pct": round((deployed_orig / max(acc_before_drift, 1e-6)) * 100.0, 2),
                    }
                )

            # Export real CSV and JSON reports
            csv_path = settings.reports_dir / f"{exp_id}.csv"
            json_path = settings.reports_dir / f"{exp_id}.json"
            if all_results:
                fieldnames = list(all_results[0].keys())
                # Ensure union of all keys (candidate_* on approach 4)
                for r in all_results:
                    for k in r.keys():
                        if k not in fieldnames:
                            fieldnames.append(k)
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(all_results)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"experiment_id": exp_id, "name": name, "config": cfg, "results": all_results}, f, indent=2)

            db.execute(
                """
                UPDATE experiment_records
                SET status = 'completed', results_json = ?, csv_path = ?, json_path = ?, completed_at = ?
                WHERE experiment_id = ?
                """,
                (to_json(all_results), str(csv_path), str(json_path), utc_now(), exp_id),
            )
            db.log_agent_activity(
                "CentralAgentOrchestrator",
                "experiment_complete",
                f"Research experiment '{name}' ({exp_id}) completed across {len(intensities)} drift intensities.",
                status="success",
                metadata={"experiment_id": exp_id, "rows": len(all_results)},
            )
            return {"experiment_id": exp_id, "status": "completed", "results": all_results, "csv_path": str(csv_path)}
        except Exception as exc:
            db.execute(
                "UPDATE experiment_records SET status = 'failed', error_message = ?, completed_at = ? WHERE experiment_id = ?",
                (str(exc), utc_now(), exp_id),
            )
            db.log_agent_activity("CentralAgentOrchestrator", "experiment_failed", f"Experiment {exp_id} failed: {exc}", status="error")
            raise

    if background:
        threading.Thread(target=_worker, daemon=True).start()
        return {"experiment_id": exp_id, "status": "running", "config": cfg}
    return _worker()

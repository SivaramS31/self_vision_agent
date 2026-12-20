from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..database import to_json, utc_now
from .base import BaseAgent


class PerformanceMonitoringAgent(BaseAgent):
    """Agent 2: Monitors confidence, latency, prediction distribution, and true accuracy when labels exist.

    Crucially, low confidence alone is flagged as a *signal to investigate*, NOT proof of accuracy degradation.
    """

    name = "PerformanceMonitoringAgent"
    role = "Monitors confidence, latency, class balance, and labeled accuracy degradation"

    def evaluate_batch(
        self,
        model_version: str,
        preds: np.ndarray,
        probs: np.ndarray,
        latencies_avg_ms: float,
        class_names: List[str],
        labels: Optional[np.ndarray] = None,
        batch_id: Optional[str] = None,
        drift_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        cfg = self.db.get_runtime_config()
        conf_thresh = float(cfg["confidence_alert_threshold"])
        acc_drop_thresh = float(cfg["accuracy_drop_threshold"])
        lat_thresh = float(cfg["latency_alert_ms"])

        # Fetch baseline accuracy from active/baseline model record
        model_row = self.db.fetch_one(
            "SELECT orig_test_accuracy FROM model_versions WHERE version = ?", (model_version,)
        )
        baseline_acc = float(model_row["orig_test_accuracy"]) if (model_row and model_row["orig_test_accuracy"] is not None) else None

        confs = np.max(probs, axis=1) if len(probs) else np.array([])
        avg_conf = float(np.mean(confs)) if len(confs) else 0.0
        p_clip = np.clip(probs, 1e-12, 1.0)
        entropies = -np.sum(p_clip * np.log(p_clip), axis=1) if len(probs) else np.array([])
        avg_ent = float(np.mean(entropies)) if len(entropies) else 0.0

        counts = np.bincount(preds, minlength=len(class_names)) if len(preds) else np.zeros(len(class_names), dtype=int)
        total = max(int(len(preds)), 1)
        class_dist = {class_names[i]: round(float(counts[i] / total), 4) for i in range(len(class_names))}

        has_gt = labels is not None and len(labels) == len(preds) and len(labels) > 0
        measured_acc: Optional[float] = None
        acc_drop: Optional[float] = None
        if has_gt:
            measured_acc = float(np.mean(preds == labels))
            if baseline_acc is not None:
                acc_drop = round(baseline_acc - measured_acc, 4)

        alert_reasons: List[str] = []
        investigation_needed = False
        degradation_confirmed = False

        if has_gt and acc_drop is not None and acc_drop >= acc_drop_thresh:
            degradation_confirmed = True
            investigation_needed = True
            alert_reasons.append(
                f"Confirmed accuracy drop of {acc_drop * 100:.1f}% vs baseline ({measured_acc * 100:.1f}% vs {baseline_acc * 100:.1f}%)."
            )

        if avg_conf < conf_thresh:
            investigation_needed = True
            alert_reasons.append(
                f"Mean confidence ({avg_conf * 100:.1f}%) below alert threshold ({conf_thresh * 100:.1f}%) — investigation recommended (not definitive proof of accuracy loss)."
            )

        if latencies_avg_ms > lat_thresh:
            investigation_needed = True
            alert_reasons.append(
                f"Inference latency ({latencies_avg_ms:.1f} ms) exceeds threshold ({lat_thresh:.1f} ms)."
            )

        snap_id = self.db.execute(
            """
            INSERT INTO monitoring_snapshots (
                model_version, batch_id, num_samples, avg_confidence, avg_entropy,
                avg_latency_ms, measured_accuracy, baseline_accuracy, accuracy_drop,
                has_ground_truth, drift_score, class_distribution_json,
                alert_triggered, alert_reasons_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_version,
                batch_id,
                int(len(preds)),
                round(avg_conf, 4),
                round(avg_ent, 4),
                round(latencies_avg_ms, 3),
                round(measured_acc, 4) if measured_acc is not None else None,
                round(baseline_acc, 4) if baseline_acc is not None else None,
                acc_drop,
                1 if has_gt else 0,
                drift_score,
                to_json(class_dist),
                1 if investigation_needed else 0,
                to_json(alert_reasons),
                utc_now(),
            ),
        )

        status = "warning" if investigation_needed else "success"
        summary = (
            f"Monitored {len(preds)} images (conf={avg_conf * 100:.1f}%, lat={latencies_avg_ms:.1f} ms"
            + (f", acc={measured_acc * 100:.1f}%" if measured_acc is not None else ", unlabeled")
            + ")."
        )
        self._record(
            "evaluate_batch",
            summary + (" " + alert_reasons[0] if alert_reasons else ""),
            status=status,
            metadata={"snapshot_id": snap_id, "degradation_confirmed": degradation_confirmed, "investigation_needed": investigation_needed},
        )
        return {
            "snapshot_id": snap_id,
            "model_version": model_version,
            "num_samples": int(len(preds)),
            "avg_confidence": round(avg_conf, 4),
            "avg_entropy": round(avg_ent, 4),
            "avg_latency_ms": round(latencies_avg_ms, 3),
            "has_ground_truth": has_gt,
            "measured_accuracy": round(measured_acc, 4) if measured_acc is not None else None,
            "baseline_accuracy": round(baseline_acc, 4) if baseline_acc is not None else None,
            "accuracy_drop": acc_drop,
            "degradation_confirmed": degradation_confirmed,
            "investigation_needed": investigation_needed,
            "alert_reasons": alert_reasons,
            "class_distribution": class_dist,
        }

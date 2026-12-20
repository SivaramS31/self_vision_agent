from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import get_settings, resolve_device
from ..database import to_json, utc_now
from ..ml.dataset_registry import ArrayImageDataset, get_eval_transform, load_split
from ..ml.drift_metrics import compute_embedding_drift_report
from ..ml.model_factory import get_pretrained_embedding_extractor
from ..ml.training import extract_embeddings
from .base import BaseAgent


class DataDriftDetectionAgent(BaseAgent):
    """Agent 3: Computes feature-based MMD^2, KS, centroid shift, and JS divergence between distributions."""

    name = "DataDriftDetectionAgent"
    role = "Feature embedding drift detection (RBF MMD^2, KS, JS divergence)"

    def __init__(self, db=None) -> None:
        super().__init__(db=db)
        self.settings = get_settings()
        self.device = resolve_device(self.settings.device)
        self._ref_cache: Optional[np.ndarray] = None
        self._ref_cache_size: int = 0

    def _get_reference_embeddings(self, max_samples: int = 350) -> np.ndarray:
        if self._ref_cache is not None and self._ref_cache_size >= max_samples:
            return self._ref_cache[:max_samples]
        ref_imgs, ref_lbls = load_split("original_train", max_samples=max_samples, seed=self.settings.random_seed)
        ds = ArrayImageDataset(ref_imgs, ref_lbls, transform=get_eval_transform(self.settings.image_size))
        enc = get_pretrained_embedding_extractor(device=self.device)
        embs = extract_embeddings(enc, ds, device=self.device, batch_size=128)
        self._ref_cache = embs
        self._ref_cache_size = len(embs)
        return embs

    def detect_drift(
        self,
        curr_images: np.ndarray,
        dataset_name: str,
        model_version: Optional[str] = None,
        batch_id: Optional[str] = None,
        drift_type: Optional[str] = None,
        ref_probs: Optional[np.ndarray] = None,
        curr_probs: Optional[np.ndarray] = None,
        accuracy_drop: Optional[float] = None,
        confidence_drop: Optional[float] = None,
        ref_max_samples: int = 350,
    ) -> Dict[str, Any]:
        cfg = self.db.get_runtime_config()
        sample_n = min(ref_max_samples, len(curr_images))
        ref_embs = self._get_reference_embeddings(max_samples=max(sample_n, 200))

        # Limit curr_images for fast responsive MMD computation
        eval_imgs = curr_images[: min(len(curr_images), 350)]
        dummy_lbls = np.zeros((len(eval_imgs),), dtype=np.int64)
        ds = ArrayImageDataset(eval_imgs, dummy_lbls, transform=get_eval_transform(self.settings.image_size))
        enc = get_pretrained_embedding_extractor(device=self.device)
        curr_embs = extract_embeddings(enc, ds, device=self.device, batch_size=128)

        # Also compute simple pixel-level image statistics comparison
        ref_imgs_stat, _ = load_split("original_train", max_samples=min(200, len(ref_embs)), seed=self.settings.random_seed)
        image_stats = {
            "ref_brightness_mean": round(float(np.mean(ref_imgs_stat)), 2),
            "curr_brightness_mean": round(float(np.mean(eval_imgs)), 2),
            "ref_contrast_std": round(float(np.std(ref_imgs_stat)), 2),
            "curr_contrast_std": round(float(np.std(eval_imgs)), 2),
        }

        report = compute_embedding_drift_report(
            ref_embeddings=ref_embs,
            curr_embeddings=curr_embs,
            ref_probs=ref_probs,
            curr_probs=curr_probs,
            thresholds=cfg,
        )

        # Distinguish data drift vs confirmed accuracy degradation
        acc_drop_thresh = float(cfg["accuracy_drop_threshold"])
        degradation_confirmed = accuracy_drop is not None and accuracy_drop >= acc_drop_thresh

        event_id = f"drift-{uuid.uuid4().hex[:8]}"
        details = {
            "feature_distribution_bins": report["feature_distribution_bins"],
            "ref_class_distribution": report["ref_class_distribution"],
            "curr_class_distribution": report["curr_class_distribution"],
            "image_stats": image_stats,
            "sigma": report["sigma"],
            "thresholds": {
                "mmd_warning": cfg["drift_mmd_warning"],
                "mmd_high": cfg["drift_mmd_high"],
                "mmd_critical": cfg["drift_mmd_critical"],
                "js_threshold": cfg["drift_js_threshold"],
            },
            "interpretation": (
                "Both feature distribution drift AND accuracy degradation detected — adaptation strongly recommended."
                if report["drift_detected"] and degradation_confirmed
                else (
                    "Data drift detected in feature embeddings; verify impact with labeled samples before assuming accuracy loss."
                    if report["drift_detected"]
                    else "Distribution closely matches reference training data."
                )
            ),
        }

        self.db.execute(
            """
            INSERT INTO drift_events (
                event_id, dataset_name, batch_id, drift_type, model_version,
                mmd_score, js_divergence, centroid_shift, mean_feature_ks,
                combined_drift_score, p_value, severity, drift_detected,
                accuracy_drop, confidence_drop, degradation_confirmed,
                workflow_triggered, ref_count, curr_count, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
            """,
            (
                event_id,
                dataset_name,
                batch_id,
                drift_type,
                model_version,
                report["mmd_score"],
                report["js_divergence"],
                report["centroid_shift"],
                report["mean_feature_ks"],
                report["combined_drift_score"],
                report["p_value"],
                report["severity"],
                1 if report["drift_detected"] else 0,
                accuracy_drop,
                confidence_drop,
                1 if degradation_confirmed else 0,
                int(len(ref_embs)),
                int(len(eval_imgs)),
                to_json(details),
                utc_now(),
            ),
        )

        self._record(
            "detect_drift",
            f"Drift analysis on {dataset_name}: MMD={report['mmd_score']:.4f}, JS={report['js_divergence']:.4f}, severity={report['severity'].upper()} (p={report['p_value']:.4f})",
            status="warning" if report["drift_detected"] else "success",
            metadata={"event_id": event_id, "severity": report["severity"], "mmd_score": report["mmd_score"]},
        )
        return {
            "event_id": event_id,
            "dataset_name": dataset_name,
            "batch_id": batch_id,
            "drift_type": drift_type,
            "model_version": model_version,
            "ref_count": int(len(ref_embs)),
            "curr_count": int(len(eval_imgs)),
            "mmd_score": report["mmd_score"],
            "js_divergence": report["js_divergence"],
            "centroid_shift": report["centroid_shift"],
            "mean_feature_ks": report["mean_feature_ks"],
            "combined_drift_score": report["combined_drift_score"],
            "p_value": report["p_value"],
            "severity": report["severity"],
            "drift_detected": report["drift_detected"],
            "accuracy_drop": accuracy_drop,
            "confidence_drop": confidence_drop,
            "degradation_confirmed": degradation_confirmed,
            "details": details,
            "created_at": utc_now(),
        }

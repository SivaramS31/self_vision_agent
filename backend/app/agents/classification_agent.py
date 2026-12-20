from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch.nn as nn
from PIL import Image

from ..config import get_settings, resolve_device
from ..database import to_json, utc_now
from ..ml.dataset_registry import ArrayImageDataset, get_class_names, get_eval_transform
from ..ml.drift_simulator import compute_image_pil_hash
from ..ml.model_factory import load_checkpoint
from ..ml.training import predict_dataset, predict_single_pil
from .base import BaseAgent


class VisionClassificationAgent(BaseAgent):
    """Agent 1: Loads the active versioned ResNet18 model and executes real inference."""

    name = "VisionClassificationAgent"
    role = "Active model inference (single & batch) with latency tracking"

    def __init__(self, db=None) -> None:
        super().__init__(db=db)
        self.settings = get_settings()
        self.device = resolve_device(self.settings.device)
        self._model_lock = threading.RLock()
        self._model: Optional[nn.Module] = None
        self._active_version: Optional[str] = None
        self._class_names: List[str] = get_class_names()
        self._image_size: int = self.settings.image_size
        self.total_inferences: int = 0
        self.try_load_active_model()

    @property
    def active_version(self) -> Optional[str]:
        return self._active_version

    @property
    def class_names(self) -> List[str]:
        return list(self._class_names)

    def has_active_model(self) -> bool:
        return self._model is not None and self._active_version is not None

    def try_load_active_model(self) -> bool:
        row = self.db.fetch_one(
            "SELECT version, weights_path FROM model_versions WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        )
        if not row:
            self.status = "awaiting_model"
            self.last_message = "No deployed model yet. Train initial baseline model."
            return False
        return self.load_version(row["version"], weights_path=Path(row["weights_path"]))

    def load_version(self, version: str, weights_path: Optional[Path] = None) -> bool:
        with self._model_lock:
            if weights_path is None:
                row = self.db.fetch_one("SELECT weights_path FROM model_versions WHERE version = ?", (version,))
                if not row:
                    raise ValueError(f"Model version '{version}' not found in database.")
                weights_path = Path(row["weights_path"])
            model, ckpt = load_checkpoint(weights_path, device=self.device)
            self._model = model
            self._active_version = version
            self._class_names = list(ckpt.get("class_names", get_class_names()))
            self._image_size = int(ckpt.get("image_size", self.settings.image_size))
            self._record(
                "load_model",
                f"Loaded active model {version} on {self.device.upper()}",
                status="success",
                metadata={"version": version, "device": self.device, "image_size": self._image_size},
            )
            return True

    def get_model_for_read(self) -> Tuple[nn.Module, str, List[str], int]:
        with self._model_lock:
            if self._model is None or self._active_version is None:
                if not self.try_load_active_model():
                    raise RuntimeError("No active model is deployed. Train the initial ResNet18 model first.")
            return self._model, self._active_version, list(self._class_names), self._image_size

    def predict_image(
        self,
        pil_image: Image.Image,
        filename: str = "upload.png",
        source: str = "upload",
        batch_tag: Optional[str] = None,
        save_upload: bool = True,
        true_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        model, version, class_names, image_size = self.get_model_for_read()
        img_rgb = pil_image.convert("RGB")
        img_hash = compute_image_pil_hash(img_rgb)

        saved_path: Optional[str] = None
        if save_upload:
            dest_dir = self.settings.images_dir / "uploads"
            dest_dir.mkdir(parents=True, exist_ok=True)
            safe_name = f"{img_hash[:12]}_{Path(filename).name}"
            full_dest = dest_dir / safe_name
            img_rgb.save(full_dest, format="PNG")
            saved_path = str(full_dest)

        result = predict_single_pil(model, img_rgb, class_names, image_size=image_size, device=self.device)
        true_idx = class_names.index(true_class) if (true_class and true_class in class_names) else None
        is_correct = int(result["predicted_index"] == true_idx) if true_idx is not None else None

        pred_id = self.db.execute(
            """
            INSERT INTO image_predictions (
                batch_tag, source, image_path, filename, image_hash, model_version,
                predicted_class, predicted_index, true_class, true_index,
                confidence, entropy, probabilities_json, latency_ms, is_correct, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                batch_tag,
                source,
                saved_path,
                filename,
                img_hash,
                version,
                result["predicted_class"],
                result["predicted_index"],
                true_class,
                true_idx,
                result["confidence"],
                result["entropy"],
                to_json(result["probabilities"]),
                result["latency_ms"],
                is_correct,
                utc_now(),
            ),
        )
        self.total_inferences += 1
        result.update(
            {
                "prediction_id": pred_id,
                "filename": filename,
                "image_hash": img_hash,
                "model_version": version,
                "image_url": f"/api/files/uploads/{Path(saved_path).name}" if saved_path else None,
            }
        )
        self._record(
            "predict",
            f"Classified {filename} as {result['predicted_class']} ({result['confidence'] * 100:.1f}%) in {result['latency_ms']:.1f} ms",
            status="success",
            metadata={"model_version": version, "confidence": result["confidence"], "latency_ms": result["latency_ms"]},
        )
        return result

    def predict_images_batch(
        self,
        items: List[Tuple[str, Image.Image]],
        batch_tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        results = []
        for fname, img in items:
            results.append(
                self.predict_image(img, filename=fname, source="batch_upload", batch_tag=batch_tag, save_upload=True)
            )
        avg_conf = float(np.mean([r["confidence"] for r in results])) if results else 0.0
        avg_lat = float(np.mean([r["latency_ms"] for r in results])) if results else 0.0
        return {
            "count": len(results),
            "model_version": self._active_version,
            "avg_confidence": round(avg_conf, 4),
            "avg_latency_ms": round(avg_lat, 3),
            "predictions": results,
        }

    def predict_arrays(
        self,
        images: np.ndarray,
        labels: Optional[np.ndarray] = None,
        return_embeddings: bool = False,
        batch_size: int = 128,
    ) -> Dict[str, Any]:
        model, version, class_names, image_size = self.get_model_for_read()
        lbls = labels if labels is not None else np.zeros((len(images),), dtype=np.int64)
        ds = ArrayImageDataset(images, lbls, transform=get_eval_transform(image_size))
        out = predict_dataset(model, ds, device=self.device, batch_size=batch_size, return_embeddings=return_embeddings)
        out["model_version"] = version
        out["class_names"] = class_names
        self.total_inferences += len(images)
        return out

    def get_status(self) -> Dict[str, Any]:
        base = super().get_status()
        base.update(
            {
                "active_model_version": self._active_version,
                "device": self.device,
                "total_inferences": self.total_inferences,
                "num_classes": len(self._class_names),
            }
        )
        return base

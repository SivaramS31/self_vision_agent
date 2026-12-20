from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Dataset configuration
    dataset_name: str = "cifar10"
    custom_dataset_path: str = ""
    image_size: int = 96
    random_seed: int = 42

    # Split sizes (CIFAR-10 defaults; configurable for larger GPU/Colab runs)
    orig_train_size: int = 8000
    orig_val_size: int = 2000
    incoming_pool_size: int = 10000
    orig_test_size: int = 2000
    drift_test_size: int = 2000

    # Compute
    device: str = "auto"

    # Default training hyperparameters
    default_epochs: int = 5
    default_batch_size: int = 64
    default_learning_rate: float = 5e-4
    default_weight_decay: float = 1e-4
    replay_ratio: float = 0.5

    # Monitoring thresholds
    confidence_alert_threshold: float = 0.72
    accuracy_drop_threshold: float = 0.05
    latency_alert_ms: float = 150.0

    # Drift detection thresholds
    drift_mmd_warning: float = 0.08
    drift_mmd_high: float = 0.16
    drift_mmd_critical: float = 0.28
    drift_js_threshold: float = 0.10

    # Active learning defaults
    active_learning_budget: float = 0.10
    active_learning_strategy: str = "hybrid"  # confidence | entropy | hybrid
    duplicate_similarity_threshold: float = 0.96

    # Safe deployment acceptance policy
    min_overall_accuracy: float = 0.65
    min_drift_improvement: float = 0.03
    max_original_accuracy_drop: float = 0.03
    min_per_class_accuracy: float = 0.40

    # Orchestrator
    auto_trigger_workflow: bool = False

    # Server
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # MLflow
    mlflow_tracking_uri: str = ""
    mlflow_experiment_name: str = "self_retrain_vision_agent"

    # Storage
    storage_dir: str = Field(default="./storage")

    @property
    def storage_path(self) -> Path:
        p = Path(self.storage_dir)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        return p

    @property
    def data_dir(self) -> Path:
        return self.storage_path / "data"

    @property
    def models_dir(self) -> Path:
        return self.storage_path / "models"

    @property
    def images_dir(self) -> Path:
        return self.storage_path / "images"

    @property
    def reports_dir(self) -> Path:
        return self.storage_path / "reports"

    @property
    def db_path(self) -> Path:
        return self.storage_path / "app.db"

    @property
    def active_pointer_path(self) -> Path:
        return self.models_dir / "active_pointer.json"

    @property
    def resolved_mlflow_uri(self) -> str:
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        mlruns_path = self.storage_path / "mlruns"
        mlruns_path.mkdir(parents=True, exist_ok=True)
        # On Windows MLflow expects a forward-slash file URI
        return mlruns_path.as_uri()

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        for d in (
            self.storage_path,
            self.data_dir,
            self.models_dir,
            self.images_dir,
            self.images_dir / "uploads",
            self.images_dir / "active_learning",
            self.images_dir / "labeled",
            self.images_dir / "drifted_previews",
            self.reports_dir,
            self.storage_path / "mlruns",
        ):
            d.mkdir(parents=True, exist_ok=True)


def resolve_device(requested: str = "auto") -> str:
    import torch

    req = (requested or "auto").lower()
    if req == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


# Runtime mutable policy/thresholds cache loaded from DB on startup
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

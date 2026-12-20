from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import get_settings

logger = logging.getLogger(__name__)


class MLflowTracker:
    """Lightweight safe wrapper around MLflow local file tracking."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._mlflow = None
        self._initialized = False

    def _ensure_init(self) -> bool:
        if self._initialized:
            return self._mlflow is not None
        self._initialized = True
        try:
            import mlflow

            mlflow.set_tracking_uri(self.settings.resolved_mlflow_uri)
            mlflow.set_experiment(self.settings.mlflow_experiment_name)
            self._mlflow = mlflow
            return True
        except Exception as exc:
            logger.warning("MLflow unavailable, continuing with SQLite tracking only: %s", exc)
            self._mlflow = None
            return False

    def log_training_run(
        self,
        run_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        tags: Optional[Dict[str, str]] = None,
        artifact_path: Optional[Path] = None,
    ) -> Optional[str]:
        if not self._ensure_init():
            return None
        try:
            with self._mlflow.start_run(run_name=run_name) as run:
                for k, v in params.items():
                    self._mlflow.log_param(k, str(v)[:250])
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        self._mlflow.log_metric(k, float(v))
                if tags:
                    self._mlflow.set_tags({k: str(v)[:250] for k, v in tags.items()})
                if artifact_path and artifact_path.exists():
                    self._mlflow.log_artifact(str(artifact_path))
                return run.info.run_id
        except Exception as exc:
            logger.warning("MLflow logging failed for %s: %s", run_name, exc)
            return None


_tracker: Optional[MLflowTracker] = None


def get_mlflow_tracker() -> MLflowTracker:
    global _tracker
    if _tracker is None:
        _tracker = MLflowTracker()
    return _tracker

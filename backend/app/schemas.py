from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class InitialTrainRequest(BaseModel):
    epochs: Optional[int] = Field(default=None, ge=1, le=100)
    batch_size: Optional[int] = Field(default=None, ge=8, le=512)
    learning_rate: Optional[float] = Field(default=None, gt=0, le=0.1)
    max_train_samples: Optional[int] = Field(default=None, ge=100)
    max_val_samples: Optional[int] = Field(default=None, ge=50)
    prepare_data_if_missing: bool = True
    background: bool = True


class DriftSimulateRequest(BaseModel):
    drift_type: str = Field(
        default="brightness",
        description="brightness|contrast|gaussian_blur|gaussian_noise|rotation|compression|color_shift|combined",
    )
    intensity: float = Field(default=0.6, ge=0.0, le=1.0)
    affected_ratio: float = Field(default=1.0, ge=0.05, le=1.0)
    num_samples: int = Field(default=400, ge=40, le=5000)
    source_split: str = Field(default="incoming_pool")
    name: Optional[str] = None
    seed: int = 42
    evaluate_current_model: bool = True


class DriftDetectRequest(BaseModel):
    batch_id: Optional[str] = None
    dataset_split: str = Field(default="original_val", description="original_val|fixed_drifted_test|drifted_batch")
    max_samples: int = Field(default=300, ge=30, le=2000)
    auto_trigger: Optional[bool] = None


class ActiveLearningSelectRequest(BaseModel):
    batch_id: Optional[str] = None
    dataset_split: Optional[str] = None
    budget_ratio: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    strategy: Optional[str] = Field(default=None, description="confidence|entropy|margin|hybrid")
    max_pool_samples: int = Field(default=400, ge=20, le=5000)
    allow_duplicates: bool = False


class LabelSubmissionItem(BaseModel):
    sample_id: str
    label: str


class LabelSubmitRequest(BaseModel):
    items: Optional[List[LabelSubmissionItem]] = None
    sample_id: Optional[str] = None
    label: Optional[str] = None
    skip: bool = False


class RetrainingStartRequest(BaseModel):
    epochs: Optional[int] = Field(default=None, ge=1, le=100)
    batch_size: Optional[int] = Field(default=None, ge=8, le=512)
    learning_rate: Optional[float] = Field(default=None, gt=0, le=0.1)
    replay_ratio: Optional[float] = Field(default=None, ge=0.1, le=1.0)
    freeze_backbone: bool = False
    auto_evaluate: bool = True
    auto_deploy: bool = False
    trigger_source: str = "manual"
    background: bool = True


class EvaluationRunRequest(BaseModel):
    challenger_version: str
    champion_version: Optional[str] = None
    batch_id: Optional[str] = None
    apply_deployment_policy: bool = False


class DeployRequest(BaseModel):
    version: str
    eval_id: Optional[str] = None
    force: bool = False
    reason: Optional[str] = None


class RollbackRequest(BaseModel):
    target_version: Optional[str] = None
    reason: Optional[str] = "Manual rollback from dashboard"


class PolicyUpdateRequest(BaseModel):
    confidence_alert_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    accuracy_drop_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    latency_alert_ms: Optional[float] = Field(default=None, ge=1.0)
    drift_mmd_warning: Optional[float] = Field(default=None, ge=0.0)
    drift_mmd_high: Optional[float] = Field(default=None, ge=0.0)
    drift_mmd_critical: Optional[float] = Field(default=None, ge=0.0)
    drift_js_threshold: Optional[float] = Field(default=None, ge=0.0)
    active_learning_budget: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    active_learning_strategy: Optional[str] = None
    duplicate_similarity_threshold: Optional[float] = Field(default=None, ge=0.5, le=1.0)
    min_overall_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_drift_improvement: Optional[float] = Field(default=None, ge=-0.5, le=1.0)
    max_original_accuracy_drop: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    min_per_class_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    default_epochs: Optional[int] = Field(default=None, ge=1, le=50)
    default_batch_size: Optional[int] = Field(default=None, ge=8, le=512)
    default_learning_rate: Optional[float] = Field(default=None, gt=0, le=0.1)
    replay_ratio: Optional[float] = Field(default=None, ge=0.1, le=1.0)
    auto_trigger_workflow: Optional[bool] = None


class WorkflowTriggerRequest(BaseModel):
    batch_id: Optional[str] = None
    dataset_split: str = "fixed_drifted_test"
    budget_ratio: Optional[float] = None
    auto_deploy: bool = True


class ExperimentRunRequest(BaseModel):
    name: str = "Drift Adaptation Benchmark"
    drift_type: str = "combined"
    drift_intensities: List[float] = Field(default_factory=lambda: [0.4, 0.7])
    labeling_budget: float = Field(default=0.10, gt=0.0, le=1.0)
    pool_size: int = Field(default=600, ge=100, le=4000)
    retrain_epochs: int = Field(default=3, ge=1, le=20)
    background: bool = True


class GenericResponse(BaseModel):
    status: str = "ok"
    message: str = ""
    data: Optional[Dict[str, Any]] = None

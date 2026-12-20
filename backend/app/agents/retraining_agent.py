from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..config import get_settings, resolve_device
from ..database import from_json, to_json, utc_now
from ..ml.dataset_registry import (
    ArrayImageDataset,
    MixedImageDataset,
    get_class_names,
    get_eval_transform,
    get_train_transform,
    is_dataset_prepared,
    load_split,
    prepare_cifar10_splits,
)
from ..ml.mlflow_tracker import get_mlflow_tracker
from ..ml.model_factory import build_resnet18_classifier, load_checkpoint, save_checkpoint
from ..ml.training import evaluate_model_on_dataset, train_model
from .base import BaseAgent
from .dataset_agent import DatasetManagementAgent


class AutomaticRetrainingAgent(BaseAgent):
    """Agent 6: Executes baseline & incremental fine-tuning jobs safely with concurrency locking."""

    name = "AutomaticRetrainingAgent"
    role = "Model fine-tuning, progress tracking, artifact versioning & MLflow logging"

    def __init__(self, db=None, dataset_agent: Optional[DatasetManagementAgent] = None) -> None:
        super().__init__(db=db)
        self.settings = get_settings()
        self.dataset_agent = dataset_agent or DatasetManagementAgent(db=self.db)
        self.device = resolve_device(self.settings.device)
        self._job_lock = threading.Lock()
        self._active_run_id: Optional[str] = None

    def is_running(self) -> bool:
        return self._job_lock.locked()

    def _ensure_model_registry(self, class_names: List[str]) -> int:
        row = self.db.fetch_one("SELECT id FROM models WHERE name = ?", ("vision-resnet18",))
        if row:
            return int(row["id"])
        return self.db.execute(
            """
            INSERT INTO models (name, architecture, dataset_name, class_names_json, created_at)
            VALUES (?, 'resnet18', ?, ?, ?)
            """,
            ("vision-resnet18", self.settings.dataset_name, to_json(class_names), utc_now()),
        )

    def _next_model_version(self, prefix: str = "v") -> str:
        cnt = self.db.fetch_one("SELECT COUNT(*) AS c FROM model_versions")
        idx = int(cnt["c"]) + 1 if cnt else 1
        return f"{prefix}{idx}.0.0"

    def start_initial_training(
        self,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        max_train_samples: Optional[int] = None,
        max_val_samples: Optional[int] = None,
        prepare_data_if_missing: bool = True,
        background: bool = True,
        on_complete: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        if not self._job_lock.acquire(blocking=False):
            raise RuntimeError("A training or retraining job is already in progress. Please wait for it to finish.")

        cfg = self.db.get_runtime_config()
        ep = int(epochs or cfg["default_epochs"])
        bs = int(batch_size or cfg["default_batch_size"])
        lr = float(learning_rate or cfg["default_learning_rate"])
        run_id = f"run-init-{uuid.uuid4().hex[:8]}"
        self._active_run_id = run_id

        self.db.execute(
            """
            INSERT INTO training_runs (
                run_id, run_type, status, device, epochs, batch_size, learning_rate,
                current_epoch, progress_pct, train_loss_history_json, val_acc_history_json,
                logs_json, config_json, started_at
            ) VALUES (?, 'initial', 'running', ?, ?, ?, ?, 0, 0.0, '[]', '[]', '[]', ?, ?)
            """,
            (run_id, self.device, ep, bs, lr, to_json({"epochs": ep, "batch_size": bs, "learning_rate": lr}), utc_now()),
        )
        self.status = "running"
        self._record("start_initial_training", f"Started initial ResNet18 baseline training ({run_id}) on {self.device.upper()}.")

        def _worker():
            try:
                logs: List[str] = [f"[{utc_now()}] Starting initial ResNet18 training on {self.device.upper()}"]
                if prepare_data_if_missing and not is_dataset_prepared():
                    logs.append(f"[{utc_now()}] Preparing CIFAR-10 dataset splits...")
                    self._update_run(run_id, logs=logs)
                    prepare_cifar10_splits()

                class_names = get_class_names()
                model_id = self._ensure_model_registry(class_names)

                tr_imgs, tr_lbls = load_split("original_train", max_samples=max_train_samples, seed=self.settings.random_seed)
                va_imgs, va_lbls = load_split("original_val", max_samples=max_val_samples, seed=self.settings.random_seed)
                ot_imgs, ot_lbls = load_split("fixed_original_test")
                dt_imgs, dt_lbls = load_split("fixed_drifted_test")

                train_ds = ArrayImageDataset(tr_imgs, tr_lbls, transform=get_train_transform(self.settings.image_size, augment=True))
                val_ds = ArrayImageDataset(va_imgs, va_lbls, transform=get_eval_transform(self.settings.image_size))
                orig_test_ds = ArrayImageDataset(ot_imgs, ot_lbls, transform=get_eval_transform(self.settings.image_size))
                drift_test_ds = ArrayImageDataset(dt_imgs, dt_lbls, transform=get_eval_transform(self.settings.image_size))

                self.db.execute(
                    "UPDATE training_runs SET total_train_samples = ?, dataset_version = 'ds-v1.0.0' WHERE run_id = ?",
                    (len(train_ds), run_id),
                )

                model = build_resnet18_classifier(num_classes=len(class_names), pretrained=True, freeze_backbone=False)
                loss_hist: List[float] = []
                val_hist: List[float] = []

                def _cb(epoch: int, total_ep: int, loss: float, val_acc: Optional[float], msg: str):
                    loss_hist.append(round(loss, 5))
                    if val_acc is not None:
                        val_hist.append(round(val_acc, 5))
                    logs.append(f"[{utc_now()}] {msg}")
                    self._update_run(
                        run_id,
                        current_epoch=epoch,
                        progress_pct=round((epoch / max(total_ep, 1)) * 90.0, 1),
                        loss_hist=loss_hist,
                        val_hist=val_hist,
                        logs=logs,
                    )

                train_res = train_model(
                    model=model,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    device=self.device,
                    epochs=ep,
                    batch_size=bs,
                    learning_rate=lr,
                    progress_callback=_cb,
                )

                logs.append(f"[{utc_now()}] Evaluating baseline on fixed original & drifted test sets...")
                self._update_run(run_id, progress_pct=94.0, logs=logs)
                orig_eval = evaluate_model_on_dataset(model, orig_test_ds, class_names, device=self.device)
                drift_eval = evaluate_model_on_dataset(model, drift_test_ds, class_names, device=self.device)

                version = self._next_model_version("v")
                weights_path = self.settings.models_dir / f"resnet18_{version}.pt"
                save_checkpoint(
                    model=model,
                    path=weights_path,
                    class_names=class_names,
                    version=version,
                    image_size=self.settings.image_size,
                    extra={"run_id": run_id, "type": "baseline"},
                )

                mlflow_id = get_mlflow_tracker().log_training_run(
                    run_name=f"initial_{version}",
                    params={"version": version, "epochs": ep, "batch_size": bs, "lr": lr, "train_samples": len(train_ds)},
                    metrics={
                        "orig_test_accuracy": orig_eval["accuracy"],
                        "drift_test_accuracy": drift_eval["accuracy"],
                        "orig_f1_macro": orig_eval["f1_macro"],
                        "drift_f1_macro": drift_eval["f1_macro"],
                        "avg_latency_ms": orig_eval["avg_latency_ms"],
                        "duration_sec": train_res["duration_sec"],
                    },
                    tags={"role": "baseline", "dataset": self.settings.dataset_name},
                )

                self.db.execute(
                    """
                    INSERT INTO model_versions (
                        model_id, version, parent_version, role, deployment_status, weights_path,
                        dataset_version, mlflow_run_id, architecture, config_json, metrics_json,
                        orig_test_accuracy, drift_test_accuracy, avg_latency_ms, is_active, created_at
                    ) VALUES (?, ?, NULL, 'baseline', 'trained', ?, 'ds-v1.0.0', ?, 'resnet18', ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        model_id,
                        version,
                        str(weights_path),
                        mlflow_id,
                        to_json({"epochs": ep, "batch_size": bs, "learning_rate": lr, "train_samples": len(train_ds)}),
                        to_json({"original_test": orig_eval, "drifted_test": drift_eval}),
                        orig_eval["accuracy"],
                        drift_eval["accuracy"],
                        orig_eval["avg_latency_ms"],
                        utc_now(),
                    ),
                )

                logs.append(
                    f"[{utc_now()}] Completed {version}: orig_acc={orig_eval['accuracy']*100:.2f}%, drift_acc={drift_eval['accuracy']*100:.2f}%, duration={train_res['duration_sec']}s"
                )
                self.db.execute(
                    """
                    UPDATE training_runs
                    SET model_version = ?, status = 'completed', progress_pct = 100.0,
                        duration_sec = ?, mlflow_run_id = ?, logs_json = ?, completed_at = ?
                    WHERE run_id = ?
                    """,
                    (version, train_res["duration_sec"], mlflow_id, to_json(logs), utc_now(), run_id),
                )
                self._record(
                    "initial_training_complete",
                    f"Baseline model {version} trained: orig_acc={orig_eval['accuracy']*100:.2f}%, drift_acc={drift_eval['accuracy']*100:.2f}% ({train_res['duration_sec']}s)",
                    status="success",
                    metadata={"run_id": run_id, "version": version, "orig_acc": orig_eval["accuracy"], "drift_acc": drift_eval["accuracy"]},
                )
                result = {
                    "run_id": run_id,
                    "status": "completed",
                    "model_version": version,
                    "orig_eval": orig_eval,
                    "drift_eval": drift_eval,
                    "duration_sec": train_res["duration_sec"],
                }
                if on_complete:
                    on_complete(result)
                return result
            except Exception as exc:
                self.db.execute(
                    "UPDATE training_runs SET status = 'failed', error_message = ?, completed_at = ? WHERE run_id = ?",
                    (str(exc), utc_now(), run_id),
                )
                self._record("initial_training_failed", f"Initial training {run_id} failed: {exc}", status="error")
                raise
            finally:
                self._active_run_id = None
                self.status = "idle"
                self._job_lock.release()

        if background:
            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            return {"run_id": run_id, "status": "running", "device": self.device, "epochs": ep, "batch_size": bs}
        return _worker()

    def start_retraining(
        self,
        parent_version: str,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        replay_ratio: Optional[float] = None,
        freeze_backbone: bool = False,
        trigger_source: str = "manual",
        background: bool = True,
        on_complete: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        if not self._job_lock.acquire(blocking=False):
            raise RuntimeError("A training or retraining job is already running.")

        cfg = self.db.get_runtime_config()
        ep = int(epochs or max(2, min(int(cfg["default_epochs"]), 5)))
        bs = int(batch_size or cfg["default_batch_size"])
        lr = float(learning_rate or (float(cfg["default_learning_rate"]) * 0.4))
        rep = float(replay_ratio if replay_ratio is not None else cfg["replay_ratio"])
        run_id = f"run-retrain-{uuid.uuid4().hex[:8]}"
        self._active_run_id = run_id

        self.db.execute(
            """
            INSERT INTO training_runs (
                run_id, parent_version, run_type, status, device, epochs, batch_size, learning_rate,
                current_epoch, progress_pct, train_loss_history_json, val_acc_history_json,
                logs_json, config_json, started_at
            ) VALUES (?, ?, 'retraining', 'running', ?, ?, ?, ?, 0, 0.0, '[]', '[]', '[]', ?, ?)
            """,
            (
                run_id,
                parent_version,
                self.device,
                ep,
                bs,
                lr,
                to_json({"epochs": ep, "batch_size": bs, "learning_rate": lr, "replay_ratio": rep, "freeze_backbone": freeze_backbone, "trigger_source": trigger_source}),
                utc_now(),
            ),
        )
        self.status = "running"
        self._record(
            "start_retraining",
            f"Started retraining candidate from {parent_version} ({run_id}, trigger={trigger_source}, replay={rep*100:.0f}%).",
        )

        def _worker():
            try:
                logs: List[str] = [f"[{utc_now()}] Retraining candidate from champion {parent_version} on {self.device.upper()}"]
                parent_row = self.db.fetch_one("SELECT * FROM model_versions WHERE version = ?", (parent_version,))
                if not parent_row:
                    raise ValueError(f"Parent champion version '{parent_version}' not found.")

                ds_bundle = self.dataset_agent.build_retraining_dataset(replay_ratio=rep, seed=self.settings.random_seed + int(time.time()) % 1000)
                class_names = get_class_names()
                model_id = self._ensure_model_registry(class_names)

                train_ds = MixedImageDataset(
                    arrays=ds_bundle["replay_images"],
                    array_labels=ds_bundle["replay_labels"],
                    file_paths=ds_bundle["new_file_paths"],
                    file_labels=ds_bundle["new_file_labels"],
                    transform=get_train_transform(self.settings.image_size, augment=True),
                )
                va_imgs, va_lbls = load_split("original_val")
                val_ds = ArrayImageDataset(va_imgs, va_lbls, transform=get_eval_transform(self.settings.image_size))

                self.db.execute(
                    """
                    UPDATE training_runs
                    SET dataset_version = ?, total_train_samples = ?, new_labeled_samples = ?, replay_samples = ?
                    WHERE run_id = ?
                    """,
                    (
                        ds_bundle["dataset_version"],
                        ds_bundle["effective_total"],
                        ds_bundle["unique_new_count"],
                        ds_bundle["replay_count"],
                        run_id,
                    ),
                )
                logs.append(
                    f"[{utc_now()}] Dataset {ds_bundle['dataset_version']}: {ds_bundle['replay_count']} replay + {ds_bundle['unique_new_count']} unique new labeled (effective={ds_bundle['effective_total']})"
                )
                self._update_run(run_id, logs=logs)

                model, _ = load_checkpoint(Path(parent_row["weights_path"]), device=self.device)
                if freeze_backbone:
                    for name, p in model.named_parameters():
                        p.requires_grad = name.startswith("fc.") or name.startswith("layer4.")

                loss_hist: List[float] = []
                val_hist: List[float] = []

                def _cb(epoch: int, total_ep: int, loss: float, val_acc: Optional[float], msg: str):
                    loss_hist.append(round(loss, 5))
                    if val_acc is not None:
                        val_hist.append(round(val_acc, 5))
                    logs.append(f"[{utc_now()}] {msg}")
                    self._update_run(
                        run_id,
                        current_epoch=epoch,
                        progress_pct=round((epoch / max(total_ep, 1)) * 92.0, 1),
                        loss_hist=loss_hist,
                        val_hist=val_hist,
                        logs=logs,
                    )

                train_res = train_model(
                    model=model,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    device=self.device,
                    epochs=ep,
                    batch_size=bs,
                    learning_rate=lr,
                    progress_callback=_cb,
                )

                version = self._next_model_version("v")
                weights_path = self.settings.models_dir / f"resnet18_{version}.pt"
                save_checkpoint(
                    model=model,
                    path=weights_path,
                    class_names=class_names,
                    version=version,
                    image_size=self.settings.image_size,
                    extra={"run_id": run_id, "parent_version": parent_version, "dataset_version": ds_bundle["dataset_version"]},
                )

                mlflow_id = get_mlflow_tracker().log_training_run(
                    run_name=f"retrain_{version}",
                    params={
                        "version": version,
                        "parent_version": parent_version,
                        "dataset_version": ds_bundle["dataset_version"],
                        "epochs": ep,
                        "batch_size": bs,
                        "lr": lr,
                        "replay_ratio": rep,
                        "new_labeled_count": ds_bundle["unique_new_count"],
                    },
                    metrics={
                        "best_val_acc": train_res["best_val_acc"],
                        "final_loss": train_res["final_loss"],
                        "duration_sec": train_res["duration_sec"],
                    },
                    tags={"role": "challenger", "trigger_source": trigger_source},
                )

                self.db.execute(
                    """
                    INSERT INTO model_versions (
                        model_id, version, parent_version, role, deployment_status, weights_path,
                        dataset_version, mlflow_run_id, architecture, config_json, metrics_json,
                        is_active, created_at
                    ) VALUES (?, ?, ?, 'challenger', 'trained', ?, ?, ?, 'resnet18', ?, '{}', 0, ?)
                    """,
                    (
                        model_id,
                        version,
                        parent_version,
                        str(weights_path),
                        ds_bundle["dataset_version"],
                        mlflow_id,
                        to_json(
                            {
                                "epochs": ep,
                                "batch_size": bs,
                                "learning_rate": lr,
                                "replay_ratio": rep,
                                "new_labeled_samples": ds_bundle["unique_new_count"],
                                "replay_samples": ds_bundle["replay_count"],
                            }
                        ),
                        utc_now(),
                    ),
                )

                logs.append(f"[{utc_now()}] Saved candidate model {version} in {train_res['duration_sec']}s (best_val_acc={train_res['best_val_acc']*100:.2f}%)")
                self.db.execute(
                    """
                    UPDATE training_runs
                    SET model_version = ?, status = 'completed', progress_pct = 100.0,
                        duration_sec = ?, mlflow_run_id = ?, logs_json = ?, completed_at = ?
                    WHERE run_id = ?
                    """,
                    (version, train_res["duration_sec"], mlflow_id, to_json(logs), utc_now(), run_id),
                )
                self._record(
                    "retraining_complete",
                    f"Candidate {version} trained from {parent_version} ({ds_bundle['unique_new_count']} new labels, {train_res['duration_sec']}s).",
                    status="success",
                    metadata={"run_id": run_id, "challenger_version": version, "duration_sec": train_res["duration_sec"]},
                )
                result = {
                    "run_id": run_id,
                    "status": "completed",
                    "challenger_version": version,
                    "parent_version": parent_version,
                    "dataset_version": ds_bundle["dataset_version"],
                    "duration_sec": train_res["duration_sec"],
                    "best_val_acc": train_res["best_val_acc"],
                }
                if on_complete:
                    on_complete(result)
                return result
            except Exception as exc:
                self.db.execute(
                    "UPDATE training_runs SET status = 'failed', error_message = ?, completed_at = ? WHERE run_id = ?",
                    (str(exc), utc_now(), run_id),
                )
                self._record("retraining_failed", f"Retraining {run_id} failed: {exc}", status="error")
                raise
            finally:
                self._active_run_id = None
                self.status = "idle"
                self._job_lock.release()

        if background:
            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            return {"run_id": run_id, "status": "running", "parent_version": parent_version, "device": self.device}
        return _worker()

    def _update_run(
        self,
        run_id: str,
        current_epoch: Optional[int] = None,
        progress_pct: Optional[float] = None,
        loss_hist: Optional[List[float]] = None,
        val_hist: Optional[List[float]] = None,
        logs: Optional[List[str]] = None,
    ) -> None:
        parts = []
        params: List[Any] = []
        if current_epoch is not None:
            parts.append("current_epoch = ?")
            params.append(current_epoch)
        if progress_pct is not None:
            parts.append("progress_pct = ?")
            params.append(progress_pct)
        if loss_hist is not None:
            parts.append("train_loss_history_json = ?")
            params.append(to_json(loss_hist))
        if val_hist is not None:
            parts.append("val_acc_history_json = ?")
            params.append(to_json(val_hist))
        if logs is not None:
            parts.append("logs_json = ?")
            params.append(to_json(logs))
        if not parts:
            return
        params.append(run_id)
        self.db.execute(f"UPDATE training_runs SET {', '.join(parts)} WHERE run_id = ?", params)

    def get_latest_status(self) -> Dict[str, Any]:
        row = self.db.fetch_one("SELECT * FROM training_runs ORDER BY id DESC LIMIT 1")
        if not row:
            return {"is_running": False, "latest_run": None}
        return {
            "is_running": self.is_running(),
            "active_run_id": self._active_run_id,
            "latest_run": {
                **row,
                "train_loss_history": from_json(row.get("train_loss_history_json"), []),
                "val_acc_history": from_json(row.get("val_acc_history_json"), []),
                "logs": from_json(row.get("logs_json"), []),
                "config": from_json(row.get("config_json"), {}),
            },
        }

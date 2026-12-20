from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Set

import numpy as np

from ..database import get_db, utc_now
from .active_learning_agent import ActiveLearningAgent
from .base import BaseAgent
from .classification_agent import VisionClassificationAgent
from .dataset_agent import DatasetManagementAgent
from .deployment_agent import SafeDeploymentAgent
from .drift_agent import DataDriftDetectionAgent
from .evaluation_agent import ModelEvaluationAgent
from .monitoring_agent import PerformanceMonitoringAgent
from .retraining_agent import AutomaticRetrainingAgent

VALID_STATES = [
    "IDLE",
    "MONITORING",
    "DRIFT_DETECTED",
    "SAMPLE_SELECTION",
    "WAITING_FOR_LABELS",
    "RETRAINING",
    "EVALUATING",
    "DEPLOYMENT_APPROVED",
    "DEPLOYMENT_REJECTED",
]

ALLOWED_TRANSITIONS: Dict[str, Set[str]] = {
    "IDLE": {"MONITORING", "DRIFT_DETECTED", "SAMPLE_SELECTION", "RETRAINING", "EVALUATING"},
    "MONITORING": {"IDLE", "MONITORING", "DRIFT_DETECTED", "SAMPLE_SELECTION", "RETRAINING"},
    "DRIFT_DETECTED": {"MONITORING", "SAMPLE_SELECTION", "WAITING_FOR_LABELS", "RETRAINING"},
    "SAMPLE_SELECTION": {"WAITING_FOR_LABELS", "MONITORING", "RETRAINING"},
    "WAITING_FOR_LABELS": {"RETRAINING", "SAMPLE_SELECTION", "MONITORING"},
    "RETRAINING": {"EVALUATING", "MONITORING", "IDLE"},
    "EVALUATING": {"DEPLOYMENT_APPROVED", "DEPLOYMENT_REJECTED", "MONITORING"},
    "DEPLOYMENT_APPROVED": {"MONITORING", "IDLE"},
    "DEPLOYMENT_REJECTED": {"MONITORING", "IDLE", "SAMPLE_SELECTION", "WAITING_FOR_LABELS"},
}


class CentralAgentOrchestrator(BaseAgent):
    """Agent 9: Coordinates all 8 functional agents via a state-driven workflow with full audit logging."""

    name = "CentralAgentOrchestrator"
    role = "State-machine workflow coordination, transition validation & audit log"

    def __init__(self) -> None:
        self.db = get_db()
        super().__init__(db=self.db)
        self._state_lock = threading.RLock()

        # Initialize all functional agents
        self.classifier = VisionClassificationAgent(db=self.db)
        self.monitor = PerformanceMonitoringAgent(db=self.db)
        self.drift_detector = DataDriftDetectionAgent(db=self.db)
        self.active_learner = ActiveLearningAgent(db=self.db)
        self.dataset_manager = DatasetManagementAgent(db=self.db)
        self.retrainer = AutomaticRetrainingAgent(db=self.db, dataset_agent=self.dataset_manager)
        self.evaluator = ModelEvaluationAgent(db=self.db)
        self.deployer = SafeDeploymentAgent(db=self.db, classification_agent=self.classifier)

        # Sync initial state with active model availability
        ws = self.get_workflow_state()
        if self.classifier.has_active_model() and ws["current_state"] == "IDLE":
            self.transition("MONITORING", "Active model loaded on startup; entering monitoring state.", allow_any=True)
        elif not self.classifier.has_active_model():
            self.transition("IDLE", "Awaiting initial baseline model training.", allow_any=True)

    def get_workflow_state(self) -> Dict[str, Any]:
        row = self.db.fetch_one("SELECT * FROM workflow_state WHERE id = 1")
        return row or {"current_state": "IDLE", "auto_trigger": 0}

    def transition(
        self,
        new_state: str,
        reason: str,
        active_batch_id: Optional[str] = None,
        active_run_id: Optional[str] = None,
        active_eval_id: Optional[str] = None,
        allow_any: bool = False,
    ) -> Dict[str, Any]:
        with self._state_lock:
            curr = self.get_workflow_state()["current_state"]
            if new_state not in VALID_STATES:
                raise ValueError(f"Invalid workflow state '{new_state}'.")
            if not allow_any and new_state != curr and new_state not in ALLOWED_TRANSITIONS.get(curr, set()):
                self._record(
                    "invalid_transition",
                    f"Blocked invalid transition {curr} -> {new_state} ({reason})",
                    status="warning",
                )
                return self.get_workflow_state()

            self.db.execute(
                """
                UPDATE workflow_state
                SET previous_state = ?, current_state = ?,
                    active_batch_id = COALESCE(?, active_batch_id),
                    active_run_id = COALESCE(?, active_run_id),
                    active_eval_id = COALESCE(?, active_eval_id),
                    last_transition_reason = ?, updated_at = ?
                WHERE id = 1
                """,
                (curr, new_state, active_batch_id, active_run_id, active_eval_id, reason, utc_now()),
            )
            self.db.log_agent_activity(
                agent_name=self.name,
                action="state_transition",
                status="info",
                workflow_state=new_state,
                message=f"Workflow transitioned {curr} -> {new_state}: {reason}",
                metadata={"from": curr, "to": new_state},
            )
            return self.get_workflow_state()

    def run_monitor_and_drift_pipeline(
        self,
        images: np.ndarray,
        dataset_name: str,
        labels: Optional[np.ndarray] = None,
        batch_id: Optional[str] = None,
        drift_type: Optional[str] = None,
        auto_trigger: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Runs Agent 1 -> Agent 2 -> Agent 3 and optionally triggers Agent 4 (Active Learning)."""
        self.transition("MONITORING", f"Analyzing incoming batch '{dataset_name}'", active_batch_id=batch_id, allow_any=True)
        pred_out = self.classifier.predict_arrays(images, labels=labels, return_embeddings=True)

        mon_res = self.monitor.evaluate_batch(
            model_version=pred_out["model_version"],
            preds=pred_out["preds"],
            probs=pred_out["probs"],
            latencies_avg_ms=pred_out["avg_latency_ms"],
            class_names=pred_out["class_names"],
            labels=labels,
            batch_id=batch_id,
        )

        # Compute reference probabilities on original_val for JS prediction-distribution comparison
        from ..ml.dataset_registry import load_split

        ref_val_imgs, ref_val_lbls = load_split("original_val", max_samples=min(250, len(images)), seed=42)
        ref_out = self.classifier.predict_arrays(ref_val_imgs, labels=ref_val_lbls, return_embeddings=False)
        ref_conf = float(np.mean(ref_out["confidences"])) if len(ref_out["confidences"]) else 0.0
        conf_drop = round(ref_conf - mon_res["avg_confidence"], 4)

        drift_res = self.drift_detector.detect_drift(
            curr_images=images,
            dataset_name=dataset_name,
            model_version=pred_out["model_version"],
            batch_id=batch_id,
            drift_type=drift_type,
            ref_probs=ref_out["probs"],
            curr_probs=pred_out["probs"],
            accuracy_drop=mon_res["accuracy_drop"],
            confidence_drop=conf_drop,
        )

        # Link drift score onto monitoring snapshot
        self.db.execute(
            "UPDATE monitoring_snapshots SET drift_score = ? WHERE id = ?",
            (drift_res["mmd_score"], mon_res["snapshot_id"]),
        )

        cfg = self.db.get_runtime_config()
        should_auto = bool(cfg["auto_trigger_workflow"] if auto_trigger is None else auto_trigger)
        queued_result = None

        if drift_res["drift_detected"] or mon_res["degradation_confirmed"]:
            self.transition(
                "DRIFT_DETECTED",
                f"Drift severity={drift_res['severity'].upper()} (MMD={drift_res['mmd_score']:.4f})",
                active_batch_id=batch_id,
            )
            if should_auto:
                self.db.execute("UPDATE drift_events SET workflow_triggered = 1 WHERE event_id = ?", (drift_res["event_id"],))
                self.transition("SAMPLE_SELECTION", "Auto-triggered active learning sample selection.", active_batch_id=batch_id)
                queued_result = self.active_learner.select_and_queue(
                    images=images,
                    probs=pred_out["probs"],
                    preds=pred_out["preds"],
                    embeddings=pred_out["embeddings"],
                    class_names=pred_out["class_names"],
                    model_version=pred_out["model_version"],
                    dataset_origin=dataset_name,
                    batch_id=batch_id,
                    oracle_labels=labels,
                )
                self.transition("WAITING_FOR_LABELS", f"Queued {queued_result['queued_count']} informative samples for human review.", active_batch_id=batch_id)
        else:
            self.transition("MONITORING", "No significant drift detected; continuing normal monitoring.")

        return {
            "monitoring": mon_res,
            "drift": drift_res,
            "workflow_triggered": queued_result is not None,
            "active_learning": queued_result,
            "workflow_state": self.get_workflow_state()["current_state"],
        }

    def run_retrain_evaluate_deploy_chain(
        self,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        replay_ratio: Optional[float] = None,
        freeze_backbone: bool = False,
        auto_evaluate: bool = True,
        auto_deploy: bool = False,
        trigger_source: str = "manual",
        background: bool = True,
    ) -> Dict[str, Any]:
        parent = self.classifier.active_version
        if not parent:
            raise RuntimeError("No active baseline model exists. Train the initial model first.")

        self.transition("RETRAINING", f"Starting candidate retraining from {parent} ({trigger_source}).", allow_any=True)

        def _after_train(res: Dict[str, Any]) -> None:
            challenger = res["challenger_version"]
            if auto_evaluate:
                self.transition("EVALUATING", f"Evaluating candidate {challenger} vs champion {parent}.", active_run_id=res["run_id"])
                eval_res = self.evaluator.evaluate_candidate(challenger_version=challenger, champion_version=parent)
                if auto_deploy:
                    if eval_res["decision"] == "approved":
                        self.transition("DEPLOYMENT_APPROVED", f"Candidate {challenger} passed all acceptance checks.", active_eval_id=eval_res["eval_id"])
                        self.deployer.deploy_version(challenger, eval_id=eval_res["eval_id"], triggered_by="orchestrator", reasons=eval_res["reasons"])
                        self.transition("MONITORING", f"Monitoring now running with newly deployed model {challenger}.")
                    else:
                        self.transition("DEPLOYMENT_REJECTED", f"Candidate {challenger} rejected by policy gate.", active_eval_id=eval_res["eval_id"])
                        self.deployer.reject_version(challenger, eval_id=eval_res["eval_id"], reasons=eval_res["reasons"], triggered_by="orchestrator")
                        self.transition("MONITORING", f"Kept champion {parent} active after rejecting {challenger}.")
                else:
                    target_state = "DEPLOYMENT_APPROVED" if eval_res["decision"] == "approved" else "DEPLOYMENT_REJECTED"
                    self.transition(target_state, f"Evaluation complete ({eval_res['decision']}); awaiting operator deployment action.", active_eval_id=eval_res["eval_id"])
            else:
                self.transition("MONITORING", f"Candidate {challenger} trained (awaiting manual evaluation).")

        return self.retrainer.start_retraining(
            parent_version=parent,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            replay_ratio=replay_ratio,
            freeze_backbone=freeze_backbone,
            trigger_source=trigger_source,
            background=background,
            on_complete=_after_train,
        )

    def get_all_agent_statuses(self) -> Dict[str, Any]:
        agents = [
            self.classifier,
            self.monitor,
            self.drift_detector,
            self.active_learner,
            self.dataset_manager,
            self.retrainer,
            self.evaluator,
            self.deployer,
            self,
        ]
        return {
            "workflow": self.get_workflow_state(),
            "states": VALID_STATES,
            "agents": [a.get_status() for a in agents],
        }


_orchestrator_instance: Optional[CentralAgentOrchestrator] = None
_orch_lock = threading.Lock()


def get_orchestrator() -> CentralAgentOrchestrator:
    global _orchestrator_instance
    if _orchestrator_instance is None:
        with _orch_lock:
            if _orchestrator_instance is None:
                _orchestrator_instance = CentralAgentOrchestrator()
    return _orchestrator_instance

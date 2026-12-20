from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import get_settings, resolve_device
from ..database import to_json, utc_now
from ..ml.dataset_registry import ArrayImageDataset, get_class_names, get_eval_transform, load_split
from ..ml.model_factory import load_checkpoint
from ..ml.training import evaluate_model_on_dataset
from .base import BaseAgent


class ModelEvaluationAgent(BaseAgent):
    """Agent 7: Evaluates champion vs challenger on identical fixed original & drifted test sets."""

    name = "ModelEvaluationAgent"
    role = "Champion-vs-challenger evaluation, forgetting checks & acceptance policy gate"

    def __init__(self, db=None) -> None:
        super().__init__(db=db)
        self.settings = get_settings()
        self.device = resolve_device(self.settings.device)

    def evaluate_candidate(
        self,
        challenger_version: str,
        champion_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        cfg = self.db.get_runtime_config()
        chal_row = self.db.fetch_one("SELECT * FROM model_versions WHERE version = ?", (challenger_version,))
        if not chal_row:
            raise ValueError(f"Challenger model '{challenger_version}' not found.")

        if champion_version is None:
            champ_row = self.db.fetch_one("SELECT * FROM model_versions WHERE is_active = 1 LIMIT 1")
            if champ_row and champ_row["version"] != challenger_version:
                champion_version = champ_row["version"]
            else:
                champ_row = None
        else:
            champ_row = self.db.fetch_one("SELECT * FROM model_versions WHERE version = ?", (champion_version,))

        class_names = get_class_names()
        ot_imgs, ot_lbls = load_split("fixed_original_test")
        dt_imgs, dt_lbls = load_split("fixed_drifted_test")
        orig_ds = ArrayImageDataset(ot_imgs, ot_lbls, transform=get_eval_transform(self.settings.image_size))
        drift_ds = ArrayImageDataset(dt_imgs, dt_lbls, transform=get_eval_transform(self.settings.image_size))

        chal_model, _ = load_checkpoint(Path(chal_row["weights_path"]), device=self.device)
        chal_orig = evaluate_model_on_dataset(chal_model, orig_ds, class_names, device=self.device)
        chal_drift = evaluate_model_on_dataset(chal_model, drift_ds, class_names, device=self.device)

        champ_orig: Optional[Dict[str, Any]] = None
        champ_drift: Optional[Dict[str, Any]] = None
        if champ_row:
            champ_model, _ = load_checkpoint(Path(champ_row["weights_path"]), device=self.device)
            champ_orig = evaluate_model_on_dataset(champ_model, orig_ds, class_names, device=self.device)
            champ_drift = evaluate_model_on_dataset(champ_model, drift_ds, class_names, device=self.device)

        criteria = {
            "min_overall_accuracy": float(cfg["min_overall_accuracy"]),
            "min_drift_improvement": float(cfg["min_drift_improvement"]),
            "max_original_accuracy_drop": float(cfg["max_original_accuracy_drop"]),
            "min_per_class_accuracy": float(cfg["min_per_class_accuracy"]),
        }

        checks: List[Dict[str, Any]] = []
        reasons: List[str] = []

        # Check 1: Minimum overall accuracy (mean of original & drifted or original accuracy)
        overall_acc = (chal_orig["accuracy"] + chal_drift["accuracy"]) / 2.0
        c1 = overall_acc >= criteria["min_overall_accuracy"]
        checks.append(
            {
                "name": "Minimum Overall Accuracy",
                "passed": c1,
                "actual": round(overall_acc, 4),
                "threshold": criteria["min_overall_accuracy"],
                "detail": f"Mean (orig/drift) = {overall_acc*100:.2f}% vs min {criteria['min_overall_accuracy']*100:.1f}%",
            }
        )
        if not c1:
            reasons.append(f"Overall accuracy {overall_acc*100:.2f}% below minimum {criteria['min_overall_accuracy']*100:.1f}%.")

        # Check 2: Per-class accuracy threshold on original test set
        min_cls_acc = chal_orig["min_class_accuracy"]
        c2 = min_cls_acc >= criteria["min_per_class_accuracy"]
        checks.append(
            {
                "name": "Per-Class Floor (Original)",
                "passed": c2,
                "actual": round(min_cls_acc, 4),
                "threshold": criteria["min_per_class_accuracy"],
                "detail": f"Lowest class acc = {min_cls_acc*100:.2f}% vs min {criteria['min_per_class_accuracy']*100:.1f}%",
            }
        )
        if not c2:
            reasons.append(f"Worst class accuracy on original data ({min_cls_acc*100:.2f}%) below {criteria['min_per_class_accuracy']*100:.1f}%.")

        forgetting_delta: Optional[float] = None
        drift_gain_delta: Optional[float] = None

        if champ_orig and champ_drift:
            # Check 3: Drift improvement
            drift_gain_delta = round(chal_drift["accuracy"] - champ_drift["accuracy"], 4)
            c3 = drift_gain_delta >= criteria["min_drift_improvement"]
            checks.append(
                {
                    "name": "Drifted Data Improvement",
                    "passed": c3,
                    "actual": drift_gain_delta,
                    "threshold": criteria["min_drift_improvement"],
                    "detail": f"{drift_gain_delta*100:+.2f}% on drifted test (need >= {criteria['min_drift_improvement']*100:+.1f}%)",
                }
            )
            if not c3:
                reasons.append(
                    f"Drifted accuracy change ({drift_gain_delta*100:+.2f}%) did not meet required improvement ({criteria['min_drift_improvement']*100:+.1f}%)."
                )

            # Check 4: Catastrophic forgetting / original regression check
            forgetting_delta = round(chal_orig["accuracy"] - champ_orig["accuracy"], 4)
            c4 = forgetting_delta >= -criteria["max_original_accuracy_drop"]
            checks.append(
                {
                    "name": "No Catastrophic Forgetting",
                    "passed": c4,
                    "actual": forgetting_delta,
                    "threshold": -criteria["max_original_accuracy_drop"],
                    "detail": f"{forgetting_delta*100:+.2f}% on original test (max drop -{criteria['max_original_accuracy_drop']*100:.1f}%)",
                }
            )
            if not c4:
                reasons.append(
                    f"Original accuracy regressed by {abs(forgetting_delta)*100:.2f}% (exceeds tolerance of {criteria['max_original_accuracy_drop']*100:.1f}%)."
                )

        all_passed = all(ch["passed"] for ch in checks)
        if champ_row is None:
            decision = "baseline" if c1 else "rejected"
            if decision == "baseline":
                reasons.append("Initial baseline evaluation completed.")
        else:
            decision = "approved" if all_passed else "rejected"
            if all_passed:
                reasons.append("Challenger passed all acceptance criteria and is approved for safe deployment.")

        eval_id = f"eval-{uuid.uuid4().hex[:8]}"
        self.db.execute(
            """
            INSERT INTO evaluation_results (
                eval_id, champion_version, challenger_version,
                orig_eval_json, drift_eval_json, champion_orig_eval_json, champion_drift_eval_json,
                acceptance_criteria_json, checks_json, decision, reasons_json,
                forgetting_delta, drift_gain_delta, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_id,
                champion_version,
                challenger_version,
                to_json(chal_orig),
                to_json(chal_drift),
                to_json(champ_orig) if champ_orig else None,
                to_json(champ_drift) if champ_drift else None,
                to_json(criteria),
                to_json(checks),
                decision,
                to_json(reasons),
                forgetting_delta,
                drift_gain_delta,
                utc_now(),
            ),
        )

        # Update challenger stored metrics
        self.db.execute(
            """
            UPDATE model_versions
            SET metrics_json = ?, orig_test_accuracy = ?, drift_test_accuracy = ?, avg_latency_ms = ?
            WHERE version = ?
            """,
            (
                to_json({"original_test": chal_orig, "drifted_test": chal_drift}),
                chal_orig["accuracy"],
                chal_drift["accuracy"],
                chal_orig["avg_latency_ms"],
                challenger_version,
            ),
        )

        self._record(
            "evaluate_candidate",
            f"Evaluated {challenger_version} vs {champion_version or 'NONE'}: {decision.upper()} (orig={chal_orig['accuracy']*100:.2f}%, drift={chal_drift['accuracy']*100:.2f}%).",
            status="success" if decision in {"approved", "baseline"} else "warning",
            metadata={"eval_id": eval_id, "decision": decision, "drift_gain_delta": drift_gain_delta, "forgetting_delta": forgetting_delta},
        )
        return {
            "eval_id": eval_id,
            "champion_version": champion_version,
            "challenger_version": challenger_version,
            "challenger_original": chal_orig,
            "challenger_drifted": chal_drift,
            "champion_original": champ_orig,
            "champion_drifted": champ_drift,
            "acceptance_criteria": criteria,
            "checks": checks,
            "decision": decision,
            "reasons": reasons,
            "forgetting_delta": forgetting_delta,
            "drift_gain_delta": drift_gain_delta,
            "created_at": utc_now(),
        }

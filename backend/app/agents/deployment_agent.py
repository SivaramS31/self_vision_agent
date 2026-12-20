from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import get_settings
from ..database import from_json, to_json, utc_now
from .base import BaseAgent
from .classification_agent import VisionClassificationAgent


class SafeDeploymentAgent(BaseAgent):
    """Agent 8: Atomic champion/challenger promotion, rejection audit, and instant rollback."""

    name = "SafeDeploymentAgent"
    role = "Atomic safe model promotion, rejection tracking & rollback management"

    def __init__(self, db=None, classification_agent: Optional[VisionClassificationAgent] = None) -> None:
        super().__init__(db=db)
        self.settings = get_settings()
        self.classification_agent = classification_agent

    def _write_pointer_atomic(self, version: str, weights_path: str) -> None:
        ptr = self.settings.active_pointer_path
        ptr.parent.mkdir(parents=True, exist_ok=True)
        tmp = ptr.with_suffix(".json.tmp")
        payload = {"active_version": version, "weights_path": weights_path, "updated_at": utc_now()}
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp.replace(ptr)

    def deploy_version(
        self,
        version: str,
        eval_id: Optional[str] = None,
        force: bool = False,
        triggered_by: str = "orchestrator",
        reasons: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        target = self.db.fetch_one("SELECT * FROM model_versions WHERE version = ?", (version,))
        if not target:
            raise ValueError(f"Model version '{version}' not found.")

        weights = Path(target["weights_path"])
        if not weights.exists() or weights.stat().st_size < 1024:
            raise RuntimeError(f"Model weights for '{version}' are missing or corrupt/incomplete.")

        current = self.db.fetch_one("SELECT version FROM model_versions WHERE is_active = 1 LIMIT 1")
        from_version = current["version"] if current else None

        # Verify evaluation gate unless explicitly deploying initial baseline or force override
        eval_row = None
        if eval_id:
            eval_row = self.db.fetch_one("SELECT * FROM evaluation_results WHERE eval_id = ?", (eval_id,))
        elif not force and target["role"] != "baseline":
            eval_row = self.db.fetch_one(
                "SELECT * FROM evaluation_results WHERE challenger_version = ? ORDER BY id DESC LIMIT 1",
                (version,),
            )

        if not force and target["role"] != "baseline" and from_version is not None:
            if not eval_row or eval_row["decision"] not in {"approved", "baseline"}:
                rej_reasons = reasons or (from_json(eval_row.get("reasons_json"), []) if eval_row else ["Candidate has not passed evaluation checks."])
                return self.reject_version(version, eval_id=eval_row["eval_id"] if eval_row else None, reasons=rej_reasons, triggered_by=triggered_by)

        # Hot-load into inference agent first so a broken checkpoint can never become active
        if self.classification_agent is not None:
            self.classification_agent.load_version(version, weights_path=weights)

        # Atomic pointer file update
        self._write_pointer_atomic(version, str(weights))

        # Update DB active pointers
        with self.db.session() as conn:
            if from_version and from_version != version:
                conn.execute(
                    "UPDATE model_versions SET is_active = 0, deployment_status = 'superseded', role = CASE WHEN role = 'champion' THEN 'archived' ELSE role END WHERE version = ?",
                    (from_version,),
                )
            conn.execute(
                "UPDATE model_versions SET is_active = 1, deployment_status = 'deployed', role = 'champion' WHERE version = ?",
                (version,),
            )
            conn.execute("UPDATE workflow_state SET active_model_version = ?, updated_at = ? WHERE id = 1", (version, utc_now()))

        action = "initial_deploy" if from_version is None else "deploy"
        final_reasons = reasons or (from_json(eval_row.get("reasons_json"), []) if eval_row else ["Approved deployment"])
        self.db.execute(
            """
            INSERT INTO deployment_history (action, from_version, to_version, eval_id, status, reasons_json, triggered_by, created_at)
            VALUES (?, ?, ?, ?, 'success', ?, ?, ?)
            """,
            (action, from_version, version, eval_row["eval_id"] if eval_row else eval_id, to_json(final_reasons), triggered_by, utc_now()),
        )
        self._record(
            "deploy",
            f"Safely deployed {version} (previous: {from_version or 'NONE'}). Pointer updated atomically.",
            status="success",
            metadata={"from_version": from_version, "to_version": version, "action": action},
        )
        return {
            "status": "deployed",
            "action": action,
            "from_version": from_version,
            "active_version": version,
            "reasons": final_reasons,
        }

    def reject_version(
        self,
        version: str,
        eval_id: Optional[str] = None,
        reasons: Optional[List[str]] = None,
        triggered_by: str = "orchestrator",
    ) -> Dict[str, Any]:
        current = self.db.fetch_one("SELECT version FROM model_versions WHERE is_active = 1 LIMIT 1")
        from_version = current["version"] if current else None
        rej_reasons = reasons or ["Failed acceptance criteria."]
        self.db.execute(
            "UPDATE model_versions SET deployment_status = 'rejected', role = 'rejected', is_active = 0 WHERE version = ?",
            (version,),
        )
        self.db.execute(
            """
            INSERT INTO deployment_history (action, from_version, to_version, eval_id, status, reasons_json, triggered_by, created_at)
            VALUES ('reject', ?, ?, ?, 'rejected', ?, ?, ?)
            """,
            (from_version, version, eval_id, to_json(rej_reasons), triggered_by, utc_now()),
        )
        self._record(
            "reject_model",
            f"Rejected candidate {version}; keeping champion {from_version or 'NONE'} active. Reason: {rej_reasons[0]}",
            status="warning",
            metadata={"rejected_version": version, "reasons": rej_reasons},
        )
        return {
            "status": "rejected",
            "rejected_version": version,
            "active_version": from_version,
            "reasons": rej_reasons,
        }

    def rollback(self, target_version: Optional[str] = None, reason: str = "Manual rollback") -> Dict[str, Any]:
        current = self.db.fetch_one("SELECT * FROM model_versions WHERE is_active = 1 LIMIT 1")
        if not current:
            raise ValueError("No active model is currently deployed.")
        from_version = current["version"]

        if target_version:
            target = self.db.fetch_one("SELECT * FROM model_versions WHERE version = ?", (target_version,))
        else:
            target = self.db.fetch_one(
                """
                SELECT * FROM model_versions
                WHERE version != ? AND deployment_status IN ('deployed', 'superseded', 'trained')
                AND role != 'rejected'
                ORDER BY id DESC LIMIT 1
                """,
                (from_version,),
            )

        if not target:
            raise ValueError("No eligible previous model version found for rollback.")
        to_version = target["version"]
        weights = Path(target["weights_path"])
        if not weights.exists():
            raise FileNotFoundError(f"Checkpoint file missing for {to_version}: {weights}")

        if self.classification_agent is not None:
            self.classification_agent.load_version(to_version, weights_path=weights)
        self._write_pointer_atomic(to_version, str(weights))

        with self.db.session() as conn:
            conn.execute("UPDATE model_versions SET is_active = 0, deployment_status = 'rolled_back' WHERE version = ?", (from_version,))
            conn.execute("UPDATE model_versions SET is_active = 1, deployment_status = 'deployed', role = 'champion' WHERE version = ?", (to_version,))
            conn.execute("UPDATE workflow_state SET active_model_version = ?, updated_at = ? WHERE id = 1", (to_version, utc_now()))

        self.db.execute(
            """
            INSERT INTO deployment_history (action, from_version, to_version, eval_id, status, reasons_json, triggered_by, created_at)
            VALUES ('rollback', ?, ?, NULL, 'success', ?, 'user', ?)
            """,
            (from_version, to_version, to_json([reason]), utc_now()),
        )
        self._record(
            "rollback",
            f"Rolled back active model from {from_version} to {to_version}. Reason: {reason}",
            status="warning",
            metadata={"from_version": from_version, "to_version": to_version, "reason": reason},
        )
        return {"status": "rolled_back", "from_version": from_version, "active_version": to_version, "reason": reason}

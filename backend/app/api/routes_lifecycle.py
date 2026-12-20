from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..agents.orchestrator import get_orchestrator
from ..database import from_json, get_db
from ..schemas import DeployRequest, EvaluationRunRequest, RetrainingStartRequest, RollbackRequest

router = APIRouter(prefix="/api", tags=["lifecycle"])


@router.post("/retraining/start")
def start_retraining(req: RetrainingStartRequest):
    orch = get_orchestrator()
    try:
        res = orch.run_retrain_evaluate_deploy_chain(
            epochs=req.epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            replay_ratio=req.replay_ratio,
            freeze_backbone=req.freeze_backbone,
            auto_evaluate=req.auto_evaluate,
            auto_deploy=req.auto_deploy,
            trigger_source=req.trigger_source,
            background=req.background,
        )
        return {"status": "ok", "data": res}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/retraining/status")
def retraining_status():
    orch = get_orchestrator()
    db = get_db()
    status = orch.retrainer.get_latest_status()
    ds_summary = orch.dataset_manager.get_summary()
    runs = db.fetch_all("SELECT run_id, model_version, parent_version, run_type, status, epochs, total_train_samples, new_labeled_samples, replay_samples, progress_pct, duration_sec, started_at, completed_at FROM training_runs ORDER BY id DESC LIMIT 15")
    return {
        "status": "ok",
        "data": {
            **status,
            "active_model_version": orch.classifier.active_version,
            "dataset_summary": ds_summary,
            "recent_runs": runs,
        },
    }


@router.post("/evaluation/run")
def run_evaluation(req: EvaluationRunRequest):
    orch = get_orchestrator()
    try:
        orch.transition("EVALUATING", f"Evaluating candidate {req.challenger_version}", allow_any=True)
        res = orch.evaluator.evaluate_candidate(
            challenger_version=req.challenger_version,
            champion_version=req.champion_version,
        )
        if req.apply_deployment_policy:
            if res["decision"] == "approved":
                orch.transition("DEPLOYMENT_APPROVED", f"Policy approved {req.challenger_version}.", active_eval_id=res["eval_id"])
                res["deployment"] = orch.deployer.deploy_version(req.challenger_version, eval_id=res["eval_id"], reasons=res["reasons"])
            else:
                orch.transition("DEPLOYMENT_REJECTED", f"Policy rejected {req.challenger_version}.", active_eval_id=res["eval_id"])
                res["deployment"] = orch.deployer.reject_version(req.challenger_version, eval_id=res["eval_id"], reasons=res["reasons"])
            orch.transition("MONITORING", "Returned to monitoring after evaluation policy gate.")
        else:
            state = "DEPLOYMENT_APPROVED" if res["decision"] in {"approved", "baseline"} else "DEPLOYMENT_REJECTED"
            orch.transition(state, f"Evaluation completed: {res['decision']}.", active_eval_id=res["eval_id"])
        return {"status": "ok", "data": res}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/evaluation/history")
def evaluation_history(limit: int = Query(default=20, ge=1, le=100)):
    db = get_db()
    rows = db.fetch_all("SELECT * FROM evaluation_results ORDER BY id DESC LIMIT ?", (limit,))
    out = []
    for r in rows:
        out.append(
            {
                "eval_id": r["eval_id"],
                "champion_version": r["champion_version"],
                "challenger_version": r["challenger_version"],
                "challenger_original": from_json(r["orig_eval_json"], {}),
                "challenger_drifted": from_json(r["drift_eval_json"], {}),
                "champion_original": from_json(r["champion_orig_eval_json"], None),
                "champion_drifted": from_json(r["champion_drift_eval_json"], None),
                "acceptance_criteria": from_json(r["acceptance_criteria_json"], {}),
                "checks": from_json(r["checks_json"], []),
                "decision": r["decision"],
                "reasons": from_json(r["reasons_json"], []),
                "forgetting_delta": r["forgetting_delta"],
                "drift_gain_delta": r["drift_gain_delta"],
                "created_at": r["created_at"],
            }
        )
    return {"status": "ok", "data": out}


@router.get("/models")
def list_models():
    db = get_db()
    rows = db.fetch_all("SELECT * FROM model_versions ORDER BY id DESC")
    history = db.fetch_all("SELECT * FROM deployment_history ORDER BY id DESC LIMIT 40")
    models = []
    for r in rows:
        models.append(
            {
                "version": r["version"],
                "parent_version": r["parent_version"],
                "role": r["role"],
                "deployment_status": r["deployment_status"],
                "dataset_version": r["dataset_version"],
                "mlflow_run_id": r["mlflow_run_id"],
                "architecture": r["architecture"],
                "config": from_json(r.get("config_json"), {}),
                "metrics": from_json(r.get("metrics_json"), {}),
                "orig_test_accuracy": r["orig_test_accuracy"],
                "drift_test_accuracy": r["drift_test_accuracy"],
                "avg_latency_ms": r["avg_latency_ms"],
                "is_active": bool(r["is_active"]),
                "created_at": r["created_at"],
            }
        )
    dep_hist = [{**h, "reasons": from_json(h.get("reasons_json"), [])} for h in history]
    return {"status": "ok", "data": {"models": models, "deployment_history": dep_hist}}


@router.get("/models/active")
def get_active_model():
    db = get_db()
    row = db.fetch_one("SELECT * FROM model_versions WHERE is_active = 1 LIMIT 1")
    if not row:
        return {"status": "ok", "data": None}
    return {
        "status": "ok",
        "data": {
            "version": row["version"],
            "role": row["role"],
            "deployment_status": row["deployment_status"],
            "dataset_version": row["dataset_version"],
            "architecture": row["architecture"],
            "orig_test_accuracy": row["orig_test_accuracy"],
            "drift_test_accuracy": row["drift_test_accuracy"],
            "avg_latency_ms": row["avg_latency_ms"],
            "config": from_json(row.get("config_json"), {}),
            "metrics": from_json(row.get("metrics_json"), {}),
            "created_at": row["created_at"],
        },
    }


@router.post("/models/deploy")
def deploy_model(req: DeployRequest):
    orch = get_orchestrator()
    try:
        res = orch.deployer.deploy_version(
            version=req.version,
            eval_id=req.eval_id,
            force=req.force,
            triggered_by="user",
            reasons=[req.reason] if req.reason else None,
        )
        if res["status"] == "deployed":
            orch.transition("MONITORING", f"Operator deployed {req.version}.", allow_any=True)
        return {"status": "ok", "data": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/models/rollback")
def rollback_model(req: RollbackRequest):
    orch = get_orchestrator()
    try:
        res = orch.deployer.rollback(target_version=req.target_version, reason=req.reason or "Manual rollback")
        orch.transition("MONITORING", f"Rolled back to {res['active_version']}.", allow_any=True)
        return {"status": "ok", "data": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

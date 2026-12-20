from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from ..agents.orchestrator import get_orchestrator
from ..config import get_settings, resolve_device
from ..database import from_json, get_db
from ..ml.dataset_registry import get_class_names, is_dataset_prepared, prepare_cifar10_splits
from ..ml.experiment_runner import run_controlled_experiment
from ..schemas import ExperimentRunRequest, PolicyUpdateRequest

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health():
    settings = get_settings()
    orch = get_orchestrator()
    return {
        "status": "ok",
        "device": resolve_device(settings.device),
        "dataset_name": settings.dataset_name,
        "dataset_prepared": is_dataset_prepared(),
        "active_model_version": orch.classifier.active_version,
        "workflow_state": orch.get_workflow_state()["current_state"],
        "class_names": get_class_names(),
    }


@router.post("/dataset/prepare")
def prepare_dataset(force: bool = False):
    try:
        meta = prepare_cifar10_splits(force=force)
        return {"status": "ok", "data": meta}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/monitoring/metrics")
def monitoring_metrics():
    db = get_db()
    orch = get_orchestrator()

    active = db.fetch_one("SELECT * FROM model_versions WHERE is_active = 1 LIMIT 1")
    baseline = db.fetch_one("SELECT * FROM model_versions WHERE role = 'baseline' ORDER BY id ASC LIMIT 1")
    if not baseline:
        baseline = db.fetch_one("SELECT * FROM model_versions ORDER BY id ASC LIMIT 1")

    latest_drift = db.fetch_one("SELECT * FROM drift_events ORDER BY id DESC LIMIT 1")
    latest_snap = db.fetch_one("SELECT * FROM monitoring_snapshots ORDER BY id DESC LIMIT 1")

    total_preds = db.fetch_one("SELECT COUNT(*) AS c FROM image_predictions")
    total_mon_imgs = db.fetch_one("SELECT COALESCE(SUM(num_samples), 0) AS c FROM monitoring_snapshots")
    selected_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM labeling_queue")
    labeled_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM labeled_images")
    pending_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM labeling_queue WHERE status = 'pending'")
    retrain_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM training_runs WHERE run_type = 'retraining'")
    deployed_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM deployment_history WHERE action IN ('deploy', 'initial_deploy') AND status = 'success'")
    rejected_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM deployment_history WHERE action = 'reject'")

    snaps = db.fetch_all("SELECT * FROM monitoring_snapshots ORDER BY id ASC LIMIT 50")
    drift_hist = db.fetch_all("SELECT event_id, dataset_name, drift_type, mmd_score, js_divergence, combined_drift_score, severity, drift_detected, created_at FROM drift_events ORDER BY id ASC LIMIT 50")
    models = db.fetch_all("SELECT version, role, deployment_status, orig_test_accuracy, drift_test_accuracy, avg_latency_ms, is_active, created_at FROM model_versions ORDER BY id ASC")
    runs = db.fetch_all("SELECT run_id, model_version, run_type, status, epochs, new_labeled_samples, replay_samples, duration_sec, started_at FROM training_runs ORDER BY id DESC LIMIT 15")
    dep_hist = db.fetch_all("SELECT * FROM deployment_history ORDER BY id DESC LIMIT 15")

    return {
        "status": "ok",
        "data": {
            "summary": {
                "active_model_version": active["version"] if active else None,
                "baseline_model_version": baseline["version"] if baseline else None,
                "baseline_accuracy": baseline["orig_test_accuracy"] if baseline else None,
                "active_orig_accuracy": active["orig_test_accuracy"] if active else None,
                "active_drift_accuracy": active["drift_test_accuracy"] if active else None,
                "current_measured_accuracy": latest_snap["measured_accuracy"] if (latest_snap and latest_snap["has_ground_truth"]) else None,
                "current_confidence": latest_snap["avg_confidence"] if latest_snap else None,
                "current_drift_score": latest_drift["mmd_score"] if latest_drift else 0.0,
                "drift_status": latest_drift["severity"] if latest_drift else "none",
                "total_images_processed": int((total_preds["c"] if total_preds else 0) + (total_mon_imgs["c"] if total_mon_imgs else 0)),
                "images_selected_for_labeling": int(selected_cnt["c"] if selected_cnt else 0),
                "images_labeled": int(labeled_cnt["c"] if labeled_cnt else 0),
                "images_pending_label": int(pending_cnt["c"] if pending_cnt else 0),
                "total_retraining_runs": int(retrain_cnt["c"] if retrain_cnt else 0),
                "successful_deployments": int(deployed_cnt["c"] if deployed_cnt else 0),
                "rejected_models": int(rejected_cnt["c"] if rejected_cnt else 0),
                "workflow_state": orch.get_workflow_state()["current_state"],
                "device": resolve_device(get_settings().device),
            },
            "monitoring_series": [
                {
                    "label": s["created_at"][11:19],
                    "batch_id": s["batch_id"] or "split",
                    "confidence": round(s["avg_confidence"] * 100, 1),
                    "accuracy": round(s["measured_accuracy"] * 100, 1) if s["measured_accuracy"] is not None else None,
                    "baseline_accuracy": round(s["baseline_accuracy"] * 100, 1) if s["baseline_accuracy"] is not None else None,
                    "drift_score": s["drift_score"],
                    "latency_ms": s["avg_latency_ms"],
                }
                for s in snaps
            ],
            "drift_series": drift_hist,
            "model_comparison": models,
            "retraining_history": runs,
            "deployment_history": [{**d, "reasons": from_json(d.get("reasons_json"), [])} for d in dep_hist],
        },
    }


@router.get("/experiments")
def list_experiments():
    db = get_db()
    rows = db.fetch_all("SELECT * FROM experiment_records ORDER BY id DESC LIMIT 25")
    out = []
    for r in rows:
        out.append(
            {
                "experiment_id": r["experiment_id"],
                "name": r["name"],
                "status": r["status"],
                "drift_type": r["drift_type"],
                "drift_intensities": from_json(r["drift_intensities_json"], []),
                "labeling_budget": r["labeling_budget"],
                "config": from_json(r["config_json"], {}),
                "results": from_json(r["results_json"], []),
                "csv_available": bool(r.get("csv_path") and Path(r["csv_path"]).exists()),
                "started_at": r["started_at"],
                "completed_at": r["completed_at"],
                "error_message": r["error_message"],
            }
        )
    return {"status": "ok", "data": out}


@router.post("/experiments/run")
def start_experiment(req: ExperimentRunRequest):
    try:
        res = run_controlled_experiment(
            name=req.name,
            drift_type=req.drift_type,
            drift_intensities=req.drift_intensities,
            labeling_budget=req.labeling_budget,
            pool_size=req.pool_size,
            retrain_epochs=req.retrain_epochs,
            background=req.background,
        )
        return {"status": "ok", "data": res}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/experiments/{experiment_id}/csv")
def download_experiment_csv(experiment_id: str):
    db = get_db()
    row = db.fetch_one("SELECT csv_path FROM experiment_records WHERE experiment_id = ?", (experiment_id,))
    if not row or not row.get("csv_path") or not Path(row["csv_path"]).exists():
        raise HTTPException(status_code=404, detail="CSV report not found.")
    return FileResponse(path=row["csv_path"], filename=f"{experiment_id}.csv", media_type="text/csv")


@router.get("/agents/status")
def agents_status():
    orch = get_orchestrator()
    return {"status": "ok", "data": orch.get_all_agent_statuses()}


@router.get("/logs")
def get_logs(limit: int = Query(default=60, ge=1, le=300), agent: Optional[str] = None):
    db = get_db()
    if agent:
        rows = db.fetch_all("SELECT * FROM agent_activity_logs WHERE agent_name = ? ORDER BY id DESC LIMIT ?", (agent, limit))
    else:
        rows = db.fetch_all("SELECT * FROM agent_activity_logs ORDER BY id DESC LIMIT ?", (limit,))
    return {
        "status": "ok",
        "data": [{**r, "metadata": from_json(r.get("metadata_json"), {})} for r in rows],
    }


@router.get("/settings")
def get_runtime_settings():
    return {"status": "ok", "data": get_db().get_runtime_config()}


@router.put("/settings")
def update_runtime_settings(req: PolicyUpdateRequest):
    updates = req.model_dump(exclude_none=True)
    cfg = get_db().update_runtime_config(updates)
    get_db().log_agent_activity(
        "CentralAgentOrchestrator",
        "update_policy",
        f"Updated runtime configuration keys: {list(updates.keys())}",
        status="info",
        metadata=updates,
    )
    return {"status": "ok", "data": cfg}


@router.get("/files/{category}/{filename}")
def serve_storage_image(category: str, filename: str):
    if category not in {"uploads", "active_learning", "labeled", "drifted_previews"}:
        raise HTTPException(status_code=400, detail="Invalid image category.")
    # Prevent path traversal
    safe_name = Path(filename).name
    path = get_settings().images_dir / category / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path=path)

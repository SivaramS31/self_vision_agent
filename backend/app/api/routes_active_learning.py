from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from ..agents.orchestrator import get_orchestrator
from ..database import from_json, get_db, utc_now
from ..ml.dataset_registry import get_class_names, load_split
from ..schemas import ActiveLearningSelectRequest, LabelSubmitRequest

router = APIRouter(prefix="/api", tags=["active_learning"])


@router.post("/active-learning/select")
def select_samples(req: ActiveLearningSelectRequest):
    db = get_db()
    orch = get_orchestrator()
    if not orch.classifier.has_active_model():
        raise HTTPException(status_code=400, detail="No active model deployed. Train baseline model first.")

    try:
        if req.batch_id:
            row = db.fetch_one("SELECT * FROM drifted_batches WHERE batch_id = ?", (req.batch_id,))
            if not row:
                raise HTTPException(status_code=404, detail=f"Drifted batch '{req.batch_id}' not found.")
            data = np.load(Path(row["manifest_path"]))
            imgs = data["images"][: req.max_pool_samples]
            lbls = data["labels"][: req.max_pool_samples]
            origin = row["name"]
            batch_id = req.batch_id
        else:
            split = req.dataset_split or "incoming_pool"
            if split == "drifted_batch":
                row = db.fetch_one("SELECT * FROM drifted_batches ORDER BY id DESC LIMIT 1")
                if not row:
                    raise HTTPException(status_code=400, detail="No drifted batch available yet.")
                data = np.load(Path(row["manifest_path"]))
                imgs = data["images"][: req.max_pool_samples]
                lbls = data["labels"][: req.max_pool_samples]
                origin = row["name"]
                batch_id = row["batch_id"]
            else:
                imgs, lbls = load_split(split, max_samples=req.max_pool_samples, seed=42)
                origin = split
                batch_id = None

        orch.transition("SAMPLE_SELECTION", f"Selecting informative samples from {origin}", active_batch_id=batch_id, allow_any=True)
        pred_out = orch.classifier.predict_arrays(imgs, labels=lbls, return_embeddings=True)
        res = orch.active_learner.select_and_queue(
            images=imgs,
            probs=pred_out["probs"],
            preds=pred_out["preds"],
            embeddings=pred_out["embeddings"],
            class_names=pred_out["class_names"],
            model_version=pred_out["model_version"],
            dataset_origin=origin,
            batch_id=batch_id,
            budget_ratio=req.budget_ratio,
            strategy=req.strategy,
            oracle_labels=lbls,
            allow_duplicates=req.allow_duplicates,
        )
        orch.transition("WAITING_FOR_LABELS", f"Queued {res['queued_count']} images awaiting human ground-truth labels.", active_batch_id=batch_id)
        return {"status": "ok", "data": res}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/labeling/queue")
def get_labeling_queue(
    status: str = Query(default="pending", description="pending|labeled|skipped|all"),
    limit: int = Query(default=60, ge=1, le=200),
):
    db = get_db()
    if status == "all":
        rows = db.fetch_all("SELECT * FROM labeling_queue ORDER BY uncertainty_score DESC, id DESC LIMIT ?", (limit,))
    else:
        rows = db.fetch_all("SELECT * FROM labeling_queue WHERE status = ? ORDER BY uncertainty_score DESC, id DESC LIMIT ?", (status, limit))

    items = []
    for r in rows:
        # Never expose oracle_label_hidden as an automatic ground-truth label in the API
        items.append(
            {
                "sample_id": r["sample_id"],
                "batch_id": r["batch_id"],
                "preview_url": r["preview_path"],
                "dataset_origin": r["dataset_origin"],
                "model_version": r["model_version"],
                "predicted_class": r["predicted_class"],
                "confidence": r["confidence"],
                "entropy": r["entropy"],
                "margin": r["margin"],
                "uncertainty_score": r["uncertainty_score"],
                "diversity_score": r["diversity_score"],
                "selection_strategy": r["selection_strategy"],
                "selection_reason": r["selection_reason"],
                "probabilities": from_json(r.get("probabilities_json"), []),
                "status": r["status"],
                "assigned_label": r["assigned_label"],
                "selected_at": r["selected_at"],
                "labeled_at": r["labeled_at"],
            }
        )

    pending_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM labeling_queue WHERE status = 'pending'")
    labeled_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM labeling_queue WHERE status = 'labeled'")
    skipped_cnt = db.fetch_one("SELECT COUNT(*) AS c FROM labeling_queue WHERE status = 'skipped'")
    total_unique = db.fetch_one("SELECT COUNT(*) AS c FROM labeled_images")
    cfg = db.get_runtime_config()

    return {
        "status": "ok",
        "data": {
            "items": items,
            "class_names": get_class_names(),
            "stats": {
                "pending": int(pending_cnt["c"]) if pending_cnt else 0,
                "labeled": int(labeled_cnt["c"]) if labeled_cnt else 0,
                "skipped": int(skipped_cnt["c"]) if skipped_cnt else 0,
                "unique_verified_labels": int(total_unique["c"]) if total_unique else 0,
                "configured_budget_ratio": cfg["active_learning_budget"],
                "configured_strategy": cfg["active_learning_strategy"],
            },
        },
    }


@router.post("/labeling/submit")
def submit_labels(req: LabelSubmitRequest):
    orch = get_orchestrator()
    db = get_db()
    results = []
    errors = []

    if req.skip and req.sample_id:
        db.execute("UPDATE labeling_queue SET status = 'skipped', labeled_at = ? WHERE sample_id = ?", (utc_now(), req.sample_id))
        return {"status": "ok", "data": {"skipped": req.sample_id}}

    targets = []
    if req.items:
        targets.extend([(it.sample_id, it.label) for it in req.items])
    elif req.sample_id and req.label:
        targets.append((req.sample_id, req.label))
    else:
        raise HTTPException(status_code=400, detail="Provide sample_id + label, or items list.")

    for sid, lbl in targets:
        try:
            res = orch.dataset_manager.validate_and_register_label(sample_id=sid, label=lbl, label_source="human")
            results.append(res)
        except Exception as exc:
            errors.append({"sample_id": sid, "error": str(exc)})

    if not results and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])

    return {"status": "ok", "data": {"saved": results, "errors": errors}}

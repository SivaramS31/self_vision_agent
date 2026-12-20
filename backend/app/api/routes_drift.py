from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from PIL import Image

from ..agents.orchestrator import get_orchestrator
from ..config import get_settings
from ..database import from_json, get_db, to_json, utc_now
from ..ml.dataset_registry import load_split
from ..ml.drift_simulator import SUPPORTED_DRIFT_TYPES, apply_drift_to_array
from ..schemas import DriftDetectRequest, DriftSimulateRequest

router = APIRouter(prefix="/api/drift", tags=["drift"])


@router.get("/types")
def list_drift_types():
    return {"status": "ok", "data": SUPPORTED_DRIFT_TYPES}


@router.get("/batches")
def list_drifted_batches():
    db = get_db()
    rows = db.fetch_all("SELECT * FROM drifted_batches ORDER BY id DESC LIMIT 40")
    out = []
    for r in rows:
        out.append({**r, "preview_paths": from_json(r.get("preview_paths_json"), [])})
    return {"status": "ok", "data": out}


@router.get("/events")
def list_drift_events(limit: int = 40):
    db = get_db()
    rows = db.fetch_all("SELECT * FROM drift_events ORDER BY id DESC LIMIT ?", (limit,))
    out = []
    for r in rows:
        out.append({**r, "details": from_json(r.get("details_json"), {})})
    return {"status": "ok", "data": out}


@router.post("/simulate")
def simulate_drift(req: DriftSimulateRequest):
    if req.drift_type not in SUPPORTED_DRIFT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported drift_type. Choose from {SUPPORTED_DRIFT_TYPES}.")
    settings = get_settings()
    db = get_db()
    orch = get_orchestrator()

    try:
        src_imgs, src_lbls = load_split(req.source_split, max_samples=req.num_samples, seed=req.seed)
        drifted_imgs, affected_mask = apply_drift_to_array(
            src_imgs,
            drift_type=req.drift_type,
            intensity=req.intensity,
            affected_ratio=req.affected_ratio,
            seed=req.seed,
        )
        batch_id = f"dbatch-{uuid.uuid4().hex[:8]}"
        out_dir = settings.data_dir / "drifted_batches"
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / f"{batch_id}.npz"
        np.savez_compressed(
            manifest_path,
            images=drifted_imgs,
            original_images=src_imgs,
            labels=src_lbls,
            affected_mask=affected_mask,
        )

        # Save side-by-side preview thumbnails for dashboard
        prev_dir = settings.images_dir / "drifted_previews"
        prev_dir.mkdir(parents=True, exist_ok=True)
        preview_paths = []
        sample_indices = np.where(affected_mask)[0][:6]
        if len(sample_indices) == 0:
            sample_indices = np.arange(min(6, len(src_imgs)))
        for k, idx in enumerate(sample_indices):
            orig_name = f"{batch_id}_{k}_orig.png"
            drift_name = f"{batch_id}_{k}_drift.png"
            Image.fromarray(src_imgs[idx]).save(prev_dir / orig_name)
            Image.fromarray(drifted_imgs[idx]).save(prev_dir / drift_name)
            preview_paths.append(
                {
                    "original_url": f"/api/files/drifted_previews/{orig_name}",
                    "drifted_url": f"/api/files/drifted_previews/{drift_name}",
                }
            )

        orig_acc = drift_acc = orig_conf = drift_conf = None
        model_version = orch.classifier.active_version
        if req.evaluate_current_model and orch.classifier.has_active_model():
            orig_out = orch.classifier.predict_arrays(src_imgs, labels=src_lbls, return_embeddings=False)
            drift_out = orch.classifier.predict_arrays(drifted_imgs, labels=src_lbls, return_embeddings=False)
            orig_acc = round(float(np.mean(orig_out["preds"] == src_lbls)), 4)
            drift_acc = round(float(np.mean(drift_out["preds"] == src_lbls)), 4)
            orig_conf = round(float(np.mean(orig_out["confidences"])), 4)
            drift_conf = round(float(np.mean(drift_out["confidences"])), 4)
            model_version = orig_out["model_version"]

        batch_name = req.name or f"{req.drift_type} (intensity={req.intensity:.2f}, {int(req.affected_ratio*100)}%)"
        db.execute(
            """
            INSERT INTO drifted_batches (
                batch_id, name, source_split, drift_type, intensity, affected_ratio,
                seed, num_samples, manifest_path, preview_paths_json,
                original_accuracy, drifted_accuracy, original_confidence, drifted_confidence,
                model_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                batch_id,
                batch_name,
                req.source_split,
                req.drift_type,
                req.intensity,
                req.affected_ratio,
                req.seed,
                int(len(drifted_imgs)),
                str(manifest_path),
                to_json(preview_paths),
                orig_acc,
                drift_acc,
                orig_conf,
                drift_conf,
                model_version,
                utc_now(),
            ),
        )
        db.log_agent_activity(
            "DataDriftDetectionAgent",
            "simulate_drift",
            f"Generated drifted batch {batch_id} ({batch_name}, n={len(drifted_imgs)})"
            + (f" — acc {orig_acc*100:.1f}% -> {drift_acc*100:.1f}%" if orig_acc is not None else ""),
            status="info",
            metadata={"batch_id": batch_id, "drift_type": req.drift_type, "intensity": req.intensity},
        )
        return {
            "status": "ok",
            "data": {
                "batch_id": batch_id,
                "name": batch_name,
                "drift_type": req.drift_type,
                "intensity": req.intensity,
                "affected_ratio": req.affected_ratio,
                "num_samples": int(len(drifted_imgs)),
                "original_accuracy": orig_acc,
                "drifted_accuracy": drift_acc,
                "original_confidence": orig_conf,
                "drifted_confidence": drift_conf,
                "model_version": model_version,
                "preview_paths": preview_paths,
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/detect")
def detect_drift(req: DriftDetectRequest):
    db = get_db()
    orch = get_orchestrator()
    if not orch.classifier.has_active_model():
        raise HTTPException(status_code=400, detail="Train an initial baseline model before running drift detection.")

    try:
        drift_type = None
        if req.batch_id:
            row = db.fetch_one("SELECT * FROM drifted_batches WHERE batch_id = ?", (req.batch_id,))
            if not row:
                raise HTTPException(status_code=404, detail=f"Drifted batch '{req.batch_id}' not found.")
            data = np.load(Path(row["manifest_path"]))
            imgs = data["images"][: req.max_samples]
            lbls = data["labels"][: req.max_samples]
            dataset_name = row["name"]
            drift_type = row["drift_type"]
            batch_id = req.batch_id
        else:
            split = req.dataset_split
            if split == "drifted_batch":
                row = db.fetch_one("SELECT * FROM drifted_batches ORDER BY id DESC LIMIT 1")
                if not row:
                    raise HTTPException(status_code=400, detail="No simulated drifted batch found. Generate one first.")
                data = np.load(Path(row["manifest_path"]))
                imgs = data["images"][: req.max_samples]
                lbls = data["labels"][: req.max_samples]
                dataset_name = row["name"]
                drift_type = row["drift_type"]
                batch_id = row["batch_id"]
            else:
                imgs, lbls = load_split(split, max_samples=req.max_samples, seed=42)
                dataset_name = split
                drift_type = "combined" if "drifted" in split else "none"
                batch_id = None

        result = orch.run_monitor_and_drift_pipeline(
            images=imgs,
            dataset_name=dataset_name,
            labels=lbls,
            batch_id=batch_id,
            drift_type=drift_type,
            auto_trigger=req.auto_trigger,
        )
        return {"status": "ok", "data": result}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

from __future__ import annotations

import io
import uuid
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from PIL import Image

from ..agents.orchestrator import get_orchestrator
from ..database import from_json, get_db
from ..schemas import InitialTrainRequest

router = APIRouter(prefix="/api", tags=["inference"])


@router.post("/train/initial")
def train_initial(req: InitialTrainRequest):
    orch = get_orchestrator()
    try:
        def _after_init(res):
            version = res.get("model_version")
            if version and not orch.classifier.has_active_model():
                orch.deployer.deploy_version(version, triggered_by="initial_training", reasons=["Initial baseline model deployment."])
                orch.transition("MONITORING", f"Baseline model {version} deployed; monitoring active.", allow_any=True)

        result = orch.retrainer.start_initial_training(
            epochs=req.epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            max_train_samples=req.max_train_samples,
            max_val_samples=req.max_val_samples,
            prepare_data_if_missing=req.prepare_data_if_missing,
            background=req.background,
            on_complete=_after_init,
        )
        return {"status": "ok", "data": result}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/predict")
async def predict_single(file: UploadFile = File(...), true_class: Optional[str] = Query(default=None)):
    orch = get_orchestrator()
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")
    try:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        result = orch.classifier.predict_image(img, filename=file.filename or "image.png", source="upload", true_class=true_class)
        return {"status": "ok", "data": result}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")


@router.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    orch = get_orchestrator()
    if not files:
        raise HTTPException(status_code=400, detail="Provide at least one image file.")
    try:
        items = []
        for f in files[:64]:
            raw = await f.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            items.append((f.filename or "image.png", img))
        batch_tag = f"upload-{uuid.uuid4().hex[:8]}"
        res = orch.classifier.predict_images_batch(items, batch_tag=batch_tag)
        return {"status": "ok", "data": res}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {exc}")


@router.get("/predictions/history")
def prediction_history(limit: int = Query(default=30, ge=1, le=200)):
    db = get_db()
    rows = db.fetch_all("SELECT * FROM image_predictions ORDER BY id DESC LIMIT ?", (limit,))
    out = []
    for r in rows:
        out.append(
            {
                **r,
                "probabilities": from_json(r.get("probabilities_json"), []),
                "image_url": f"/api/files/uploads/{r['image_path'].split(chr(92))[-1].split('/')[-1]}" if r.get("image_path") else None,
            }
        )
    return {"status": "ok", "data": out}

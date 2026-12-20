from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .agents.orchestrator import get_orchestrator
from .api import routes_active_learning, routes_drift, routes_inference, routes_lifecycle, routes_system
from .config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vision-agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.ensure_dirs()
    orch = get_orchestrator()
    logger.info(
        "Self-Retraining Vision Agent started (active_model=%s, state=%s)",
        orch.classifier.active_version,
        orch.get_workflow_state()["current_state"],
    )
    yield
    logger.info("Shutting down Self-Retraining Vision Agent.")


settings = get_settings()
app = FastAPI(
    title="Self-Retraining Vision Agent API",
    description="Autonomous framework for drift detection, active learning, continuous ResNet18 adaptation, and safe deployment.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=500, content={"status": "error", "detail": str(exc)})


app.include_router(routes_system.router)
app.include_router(routes_inference.router)
app.include_router(routes_drift.router)
app.include_router(routes_active_learning.router)
app.include_router(routes_lifecycle.router)


@app.get("/")
def root():
    return {
        "name": "Self-Retraining Vision Agent",
        "docs": "/docs",
        "health": "/api/health",
    }

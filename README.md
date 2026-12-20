# Self-Retraining Vision Agent

An autonomous, research-oriented computer vision framework for **real-time drift detection, uncertainty & diversity active learning, continuous ResNet18 model adaptation, catastrophic-forgetting evaluation, and atomic safe deployment**.

No LLM API is required for core classification, drift detection, retraining, evaluation, or deployment. Every agent executes real PyTorch and statistical computation, and zero metrics are fabricated or mocked.

---

## Architecture

### 9 Independent Modular Agents (`backend/app/agents/`)
1. **VisionClassificationAgent** — Active ResNet18 inference (single & batch), latency tracking, atomic hot-swap model reload.
2. **PerformanceMonitoringAgent** — Tracks confidence, entropy, latency, prediction class distribution, and confirmed accuracy degradation when ground-truth labels exist. Low confidence alone is treated as a signal to investigate, *not* proof of accuracy loss.
3. **DataDriftDetectionAgent** — Extracts frozen pretrained ResNet18 embeddings and computes **RBF-kernel MMD²** (with median heuristic bandwidth & permutation p-value), **Kolmogorov-Smirnov (KS)**, **centroid cosine shift**, and **Jensen-Shannon (JS)** prediction divergence.
4. **ActiveLearningAgent** — Selects informative, non-duplicate images under configurable budgets (5%, 10%, 20%) using confidence, entropy, margin, or hybrid uncertainty + cosine diversity sampling. Records selection rationale for every queued image.
5. **DatasetManagementAgent** — Manages dataset versions, image format/dimension checks, duplicate rejection, stratified replay buffer assembly, and **SHA-256 anti-leakage locks** preventing fixed test sets from entering training.
6. **AutomaticRetrainingAgent** — Fine-tunes ResNet18 on GPU (CUDA AMP) or CPU with concurrency locking, live epoch progress/loss/val accuracy tracking, logs, versioned checkpoints, and MLflow experiment logging.
7. **ModelEvaluationAgent** — Compares Champion vs Challenger on identical fixed original and fixed drifted test sets (overall accuracy, per-class accuracy, macro/weighted P/R/F1, confusion matrices, inference latency, catastrophic forgetting) against configurable acceptance thresholds.
8. **SafeDeploymentAgent** — Atomically updates `active_pointer.json` and SQLite only when evaluation passes; rejects failing candidates with audit reasons; supports instant rollback.
9. **CentralAgentOrchestrator** — State-machine coordinator (`IDLE → MONITORING → DRIFT_DETECTED → SAMPLE_SELECTION → WAITING_FOR_LABELS → RETRAINING → EVALUATING → DEPLOYMENT_APPROVED / DEPLOYMENT_REJECTED → MONITORING`) with transition validation and full audit logging.

---

## Project Structure

```
self_retrain_vision_agent/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app + CORS + lifespan init
│   │   ├── config.py            # Pydantic settings (.env)
│   │   ├── database.py          # SQLite schema (15 tables, WAL mode)
│   │   ├── schemas.py           # Request/response Pydantic models
│   │   ├── ml/                  # Dataset splits, ResNet18, drift sim/metrics, MLflow, training, research runner
│   │   ├── agents/              # 8 functional agents + central orchestrator
│   │   └── api/                 # REST API routers
│   ├── scripts/                 # CLI runners for dataset, baseline train, drift sim, research study
│   └── requirements.txt
├── frontend/                    # React + Vite + Tailwind CSS + Recharts + Axios + Lucide
├── storage/                     # Runtime datasets, model checkpoints, images, MLflow runs, CSV reports, app.db
├── .env.example
├── start_backend.bat
└── start_frontend.bat
```

---

## Windows Setup Instructions

### 1. Backend Environment
Python 3.11+ is required.
```powershell
cd c:\self_retrain_vision_agent\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# For NVIDIA GPU (recommended — RTX 3050 detected on this system):
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# Or CPU-only:
# .\.venv\Scripts\pip.exe install torch torchvision

.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Frontend Environment
Node.js 18+ (LTS) is required.
```powershell
cd c:\self_retrain_vision_agent\frontend
npm.cmd install
```

### 3. Configuration
Copy `.env.example` to `.env` if you wish to customize split sizes, device (`auto`/`cuda`/`cpu`), thresholds, or custom `ImageFolder` domain paths.

---

## Running the Application

### Start Backend (http://127.0.0.1:8000)
Double-click `start_backend.bat` or run:
```powershell
cd c:\self_retrain_vision_agent\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive API docs: **http://127.0.0.1:8000/docs**

### Start Frontend (http://localhost:5173)
Double-click `start_frontend.bat` or run:
```powershell
cd c:\self_retrain_vision_agent\frontend
npm.cmd run dev
```

---

## Step-by-Step Workflow & CLI Commands

### 1. Prepare Disjoint CIFAR-10 Splits
```powershell
cd c:\self_retrain_vision_agent\backend
.\.venv\Scripts\python.exe scripts\prepare_dataset.py
```
Creates strictly non-overlapping splits (`original_train`, `original_val`, `incoming_pool`, `fixed_original_test`, `fixed_drifted_test`) and locks SHA-256 hashes of test images.

### 2. Train Initial Baseline Model (ResNet18)
```powershell
.\.venv\Scripts\python.exe scripts\train_initial.py --epochs 5 --batch-size 64
```
(Or click **Train Baseline Model** directly in the Overview Dashboard!)

### 3. Run Drift Simulation & Detection
From CLI:
```powershell
.\.venv\Scripts\python.exe scripts\run_drift_sim.py --type combined --intensity 0.65 --num-samples 400
```
Or use the **Drift Monitoring & Simulation Lab** page to pick drift type (`brightness`, `contrast`, `gaussian_blur`, `gaussian_noise`, `rotation`, `compression`, `color_shift`, `combined`), adjust intensity, generate side-by-side previews, and run RBF MMD² + KS + JS drift detection.

### 4. Active Learning & Human Labeling
On the **Active Learning** page, run sample selection with a 5%, 10%, or 20% budget. Inspect model predictions, uncertainty & diversity scores, assign verified ground-truth labels, and save them. (Predictions are never automatically treated as ground truth.)

### 5. Retraining, Evaluation & Safe Deployment
- On the **Retraining** page, combine verified new labels with stratified replay from original training data and run manual or automatic **Retrain → Evaluate → Safe Deploy**.
- On the **Model Evaluation** page, inspect per-class accuracy, P/R/F1, confusion matrices, catastrophic forgetting deltas, and edit acceptance thresholds.
- On the **Model Versions** page, review deployed/superseded/rejected checkpoints and perform instant atomic rollback.

### 6. Run Controlled Research Evaluation (4 Approaches)
```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py --drift-type combined --intensities 0.4 0.7 --budget 0.10 --pool-size 600 --epochs 3
```
Compares on the identical baseline checkpoint and fixed test sets:
1. Static Model (no retraining)
2. Periodic Retraining (100% pool labels)
3. Uncertainty Active Learning + Retraining
4. Proposed Autonomous Self-Retraining Vision Agent (Hybrid AL + diversity + replay + safe deployment gate)

Exports real measured results to `storage/reports/<experiment_id>.csv` and `.json`, viewable and downloadable on the **Research Evaluation** dashboard page.

### 7. Inspect MLflow Tracking UI (Optional)
```powershell
cd c:\self_retrain_vision_agent\backend
.\.venv\Scripts\mlflow.exe ui --backend-store-uri ..\storage\mlruns --port 5000
```

---

## Switching to Another Vision Domain
To use a custom dataset (waste classification, fruit classification, industrial defect detection), organize images into class subfolders (`ImageFolder` format) and call `register_custom_imagefolder_dataset()` in `backend/app/ml/dataset_registry.py` or set `DATASET_NAME` and `CUSTOM_DATASET_PATH` in `.env`.
#   s e l f _ r e t r a i n _ v i s i o n _ a g e n t  
 #   s e l f _ r e t r a i n _ v i s i o n _ a g e n t  
 #   s e l f _ v i s i o n _ a g e n t  
 
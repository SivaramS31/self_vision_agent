from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import get_settings


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_json(val: Any) -> str:
    return json.dumps(val, default=str)


def from_json(val: Optional[str], default: Any = None) -> Any:
    if val is None or val == "":
        return default
    try:
        return json.loads(val)
    except Exception:
        return default


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    architecture TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    class_names_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT UNIQUE NOT NULL,
    dataset_name TEXT NOT NULL,
    parent_version TEXT,
    orig_train_count INTEGER NOT NULL DEFAULT 0,
    new_labeled_count INTEGER NOT NULL DEFAULT 0,
    val_count INTEGER NOT NULL DEFAULT 0,
    fixed_orig_test_count INTEGER NOT NULL DEFAULT 0,
    fixed_drift_test_count INTEGER NOT NULL DEFAULT 0,
    manifest_path TEXT,
    test_hashes_locked INTEGER NOT NULL DEFAULT 1,
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    version TEXT UNIQUE NOT NULL,
    parent_version TEXT,
    role TEXT NOT NULL DEFAULT 'candidate', -- baseline | champion | challenger | archived | rejected
    deployment_status TEXT NOT NULL DEFAULT 'trained', -- trained | deployed | rejected | rolled_back | superseded
    weights_path TEXT NOT NULL,
    dataset_version TEXT,
    mlflow_run_id TEXT,
    architecture TEXT NOT NULL DEFAULT 'resnet18',
    config_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    orig_test_accuracy REAL,
    drift_test_accuracy REAL,
    avg_latency_ms REAL,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(id)
);

CREATE TABLE IF NOT EXISTS training_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT UNIQUE NOT NULL,
    model_version TEXT,
    parent_version TEXT,
    run_type TEXT NOT NULL, -- initial | retraining | experiment
    status TEXT NOT NULL, -- queued | running | completed | failed | cancelled
    dataset_version TEXT,
    device TEXT,
    epochs INTEGER,
    batch_size INTEGER,
    learning_rate REAL,
    total_train_samples INTEGER DEFAULT 0,
    new_labeled_samples INTEGER DEFAULT 0,
    replay_samples INTEGER DEFAULT 0,
    current_epoch INTEGER DEFAULT 0,
    progress_pct REAL DEFAULT 0.0,
    train_loss_history_json TEXT DEFAULT '[]',
    val_acc_history_json TEXT DEFAULT '[]',
    logs_json TEXT DEFAULT '[]',
    config_json TEXT DEFAULT '{}',
    duration_sec REAL,
    error_message TEXT,
    mlflow_run_id TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    eval_id TEXT UNIQUE NOT NULL,
    champion_version TEXT,
    challenger_version TEXT NOT NULL,
    orig_eval_json TEXT NOT NULL,
    drift_eval_json TEXT NOT NULL,
    champion_orig_eval_json TEXT,
    champion_drift_eval_json TEXT,
    acceptance_criteria_json TEXT NOT NULL,
    checks_json TEXT NOT NULL,
    decision TEXT NOT NULL, -- approved | rejected | baseline
    reasons_json TEXT NOT NULL,
    forgetting_delta REAL,
    drift_gain_delta REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drifted_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    source_split TEXT NOT NULL,
    drift_type TEXT NOT NULL,
    intensity REAL NOT NULL,
    affected_ratio REAL NOT NULL,
    seed INTEGER NOT NULL,
    num_samples INTEGER NOT NULL,
    manifest_path TEXT NOT NULL,
    preview_paths_json TEXT DEFAULT '[]',
    original_accuracy REAL,
    drifted_accuracy REAL,
    original_confidence REAL,
    drifted_confidence REAL,
    model_version TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE NOT NULL,
    dataset_name TEXT NOT NULL,
    batch_id TEXT,
    drift_type TEXT,
    model_version TEXT,
    mmd_score REAL NOT NULL,
    js_divergence REAL NOT NULL,
    centroid_shift REAL NOT NULL,
    mean_feature_ks REAL,
    combined_drift_score REAL NOT NULL,
    p_value REAL,
    severity TEXT NOT NULL, -- none | low | medium | high | critical
    drift_detected INTEGER NOT NULL DEFAULT 0,
    accuracy_drop REAL,
    confidence_drop REAL,
    degradation_confirmed INTEGER NOT NULL DEFAULT 0,
    workflow_triggered INTEGER NOT NULL DEFAULT 0,
    ref_count INTEGER DEFAULT 0,
    curr_count INTEGER DEFAULT 0,
    details_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS image_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_tag TEXT,
    source TEXT NOT NULL, -- upload | batch_upload | monitor | evaluation
    image_path TEXT,
    filename TEXT,
    image_hash TEXT,
    model_version TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    predicted_index INTEGER NOT NULL,
    true_class TEXT,
    true_index INTEGER,
    confidence REAL NOT NULL,
    entropy REAL NOT NULL,
    probabilities_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    is_correct INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS labeling_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT UNIQUE NOT NULL,
    batch_id TEXT,
    source_image_path TEXT NOT NULL,
    preview_path TEXT,
    image_hash TEXT NOT NULL,
    dataset_origin TEXT,
    model_version TEXT,
    predicted_class TEXT NOT NULL,
    predicted_index INTEGER NOT NULL,
    confidence REAL NOT NULL,
    entropy REAL NOT NULL,
    margin REAL NOT NULL,
    uncertainty_score REAL NOT NULL,
    diversity_score REAL DEFAULT 0.0,
    selection_strategy TEXT NOT NULL,
    selection_reason TEXT NOT NULL,
    probabilities_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', -- pending | labeled | skipped
    assigned_label TEXT,
    assigned_index INTEGER,
    oracle_label_hidden TEXT, -- optional metadata for research/demo only; never used automatically as ground truth
    selected_at TEXT NOT NULL,
    labeled_at TEXT
);

CREATE TABLE IF NOT EXISTS labeled_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT UNIQUE NOT NULL,
    image_path TEXT NOT NULL,
    image_hash TEXT UNIQUE NOT NULL,
    label TEXT NOT NULL,
    label_index INTEGER NOT NULL,
    label_source TEXT NOT NULL DEFAULT 'human', -- human | experiment_oracle
    origin_batch TEXT,
    dataset_version TEXT,
    metadata_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS deployment_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action TEXT NOT NULL, -- deploy | reject | rollback | initial_deploy
    from_version TEXT,
    to_version TEXT NOT NULL,
    eval_id TEXT,
    status TEXT NOT NULL, -- success | rejected | failed
    reasons_json TEXT DEFAULT '[]',
    triggered_by TEXT DEFAULT 'orchestrator',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiment_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL, -- running | completed | failed
    drift_type TEXT NOT NULL,
    drift_intensities_json TEXT NOT NULL,
    labeling_budget REAL NOT NULL,
    config_json TEXT NOT NULL,
    results_json TEXT DEFAULT '[]',
    csv_path TEXT,
    json_path TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS agent_activity_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_name TEXT NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL, -- info | success | warning | error
    workflow_state TEXT,
    message TEXT NOT NULL,
    metadata_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS monitoring_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version TEXT NOT NULL,
    batch_id TEXT,
    num_samples INTEGER NOT NULL,
    avg_confidence REAL NOT NULL,
    avg_entropy REAL,
    avg_latency_ms REAL NOT NULL,
    measured_accuracy REAL,
    baseline_accuracy REAL,
    accuracy_drop REAL,
    has_ground_truth INTEGER NOT NULL DEFAULT 0,
    drift_score REAL,
    class_distribution_json TEXT DEFAULT '{}',
    alert_triggered INTEGER NOT NULL DEFAULT 0,
    alert_reasons_json TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    current_state TEXT NOT NULL DEFAULT 'IDLE',
    previous_state TEXT,
    active_batch_id TEXT,
    active_run_id TEXT,
    active_eval_id TEXT,
    active_model_version TEXT,
    auto_trigger INTEGER NOT NULL DEFAULT 0,
    config_overrides_json TEXT NOT NULL DEFAULT '{}',
    last_transition_reason TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_created ON image_predictions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_drift_events_created ON drift_events(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_labeling_status ON labeling_queue(status);
CREATE INDEX IF NOT EXISTS idx_logs_created ON agent_activity_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_monitoring_created ON monitoring_snapshots(created_at DESC);
"""


class Database:
    def __init__(self, db_path: Optional[Path] = None):
        settings = get_settings()
        self.db_path = Path(db_path) if db_path else settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def session(self):
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.session() as conn:
            conn.executescript(SCHEMA_SQL)
            row = conn.execute("SELECT id FROM workflow_state WHERE id = 1").fetchone()
            if not row:
                settings = get_settings()
                conn.execute(
                    """
                    INSERT INTO workflow_state (
                        id, current_state, previous_state, auto_trigger,
                        config_overrides_json, last_transition_reason, updated_at
                    ) VALUES (1, 'IDLE', NULL, ?, '{}', 'Initialized system', ?)
                    """,
                    (1 if settings.auto_trigger_workflow else 0, utc_now()),
                )

    def fetch_one(self, sql: str, params: Iterable[Any] = ()) -> Optional[Dict[str, Any]]:
        with self.session() as conn:
            row = conn.execute(sql, tuple(params)).fetchone()
            return dict(row) if row else None

    def fetch_all(self, sql: str, params: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [dict(r) for r in rows]

    def execute(self, sql: str, params: Iterable[Any] = ()) -> int:
        with self.session() as conn:
            cur = conn.execute(sql, tuple(params))
            return int(cur.lastrowid or 0)

    def log_agent_activity(
        self,
        agent_name: str,
        action: str,
        message: str,
        status: str = "info",
        workflow_state: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        if workflow_state is None:
            ws = self.fetch_one("SELECT current_state FROM workflow_state WHERE id = 1")
            workflow_state = ws["current_state"] if ws else "IDLE"
        return self.execute(
            """
            INSERT INTO agent_activity_logs
            (agent_name, action, status, workflow_state, message, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (agent_name, action, status, workflow_state, message, to_json(metadata or {}), utc_now()),
        )

    def get_runtime_config(self) -> Dict[str, Any]:
        s = get_settings()
        base = {
            "confidence_alert_threshold": s.confidence_alert_threshold,
            "accuracy_drop_threshold": s.accuracy_drop_threshold,
            "latency_alert_ms": s.latency_alert_ms,
            "drift_mmd_warning": s.drift_mmd_warning,
            "drift_mmd_high": s.drift_mmd_high,
            "drift_mmd_critical": s.drift_mmd_critical,
            "drift_js_threshold": s.drift_js_threshold,
            "active_learning_budget": s.active_learning_budget,
            "active_learning_strategy": s.active_learning_strategy,
            "duplicate_similarity_threshold": s.duplicate_similarity_threshold,
            "min_overall_accuracy": s.min_overall_accuracy,
            "min_drift_improvement": s.min_drift_improvement,
            "max_original_accuracy_drop": s.max_original_accuracy_drop,
            "min_per_class_accuracy": s.min_per_class_accuracy,
            "default_epochs": s.default_epochs,
            "default_batch_size": s.default_batch_size,
            "default_learning_rate": s.default_learning_rate,
            "replay_ratio": s.replay_ratio,
            "auto_trigger_workflow": s.auto_trigger_workflow,
        }
        row = self.fetch_one("SELECT config_overrides_json, auto_trigger FROM workflow_state WHERE id = 1")
        if row:
            overrides = from_json(row.get("config_overrides_json"), {}) or {}
            base.update({k: v for k, v in overrides.items() if k in base})
            base["auto_trigger_workflow"] = bool(row.get("auto_trigger"))
        return base

    def update_runtime_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        row = self.fetch_one("SELECT config_overrides_json, auto_trigger FROM workflow_state WHERE id = 1")
        overrides = from_json(row.get("config_overrides_json"), {}) if row else {}
        auto_trigger = int(bool(row.get("auto_trigger"))) if row else 0
        for k, v in updates.items():
            if v is None:
                continue
            if k == "auto_trigger_workflow":
                auto_trigger = 1 if v else 0
            else:
                overrides[k] = v
        self.execute(
            """
            UPDATE workflow_state
            SET config_overrides_json = ?, auto_trigger = ?, updated_at = ?
            WHERE id = 1
            """,
            (to_json(overrides), auto_trigger, utc_now()),
        )
        return self.get_runtime_config()


_db_instance: Optional[Database] = None
_db_lock = threading.Lock()


def get_db() -> Database:
    global _db_instance
    if _db_instance is None:
        with _db_lock:
            if _db_instance is None:
                _db_instance = Database()
    return _db_instance

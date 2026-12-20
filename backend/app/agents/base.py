from __future__ import annotations

from typing import Any, Dict, Optional

from ..database import Database, get_db, utc_now


class BaseAgent:
    """Base class for all functional vision agents with structured audit logging."""

    name: str = "BaseAgent"
    role: str = "Generic agent"

    def __init__(self, db: Optional[Database] = None) -> None:
        self.db = db or get_db()
        self.status: str = "idle"
        self.last_run_at: Optional[str] = None
        self.last_message: str = "Initialized"
        self.last_error: Optional[str] = None

    def _record(
        self,
        action: str,
        message: str,
        status: str = "info",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.last_run_at = utc_now()
        self.last_message = message
        if status == "error":
            self.last_error = message
            self.status = "error"
        elif status == "success":
            self.last_error = None
            self.status = "ready"
        self.db.log_agent_activity(
            agent_name=self.name,
            action=action,
            message=message,
            status=status,
            metadata=metadata,
        )

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "status": self.status,
            "last_run_at": self.last_run_at,
            "last_message": self.last_message,
            "last_error": self.last_error,
        }

"""
event_logger.py
Schema-compliant JSON event writer with:
  - Atomic writes (no half-written files)
  - Periodic flush (don't lose data on crash)
  - camera_id validation on construction
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

from config import validate_camera_id

logger = logging.getLogger(__name__)


class EventLogger:
    def __init__(self, output_path: str, camera_id: str):
        self.camera_id  = validate_camera_id(camera_id)
        self.output_path = output_path
        self._buffer: List[Dict] = []
        self._events_since_flush = 0

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump([], f)

    @staticmethod
    def _now_iso8601() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def log_face_event(
        self,
        bbox: List[float],
        confidence: float,
        matched_name: Optional[str],
        similarity_score: float,
        is_authorized: bool,
        timestamp: Optional[str] = None,
    ) -> Dict:
        event = {
            "event_type": "face_match",
            "timestamp": timestamp or self._now_iso8601(),
            "camera_id": self.camera_id,
            "bbox": [round(float(v), 2) for v in bbox],
            "confidence": round(float(confidence), 4),
            "extra": {
                "matched_name": matched_name,
                "similarity_score": round(float(similarity_score), 4),
                "is_authorized": bool(is_authorized),
            },
        }
        self._buffer.append(event)
        self._events_since_flush += 1
        return event

    def flush(self) -> None:
        """Atomic JSONL write — one event per line, readers never see a half-written file."""
        tmp = self.output_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for event in self._buffer:
                f.write(json.dumps(event) + "\n")
        os.replace(tmp, self.output_path)
        self._events_since_flush = 0

    def maybe_flush(self, interval: int) -> None:
        """Call once per processed frame. Flushes every `interval` events."""
        if self._events_since_flush >= interval:
            self.flush()

    def to_jsonl(self, jsonl_path: Optional[str] = None) -> str:
        """Export as JSON Lines (one object per line) for streaming consumers."""
        jsonl_path = jsonl_path or (os.path.splitext(self.output_path)[0] + ".jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for event in self._buffer:
                f.write(json.dumps(event) + "\n")
        return jsonl_path

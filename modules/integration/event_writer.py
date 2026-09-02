"""
modules/integration/event_writer.py
Thread-safe, append-only JSONL event writer shared by the orchestrator.
"""
import json
import logging
import os
import threading

log = logging.getLogger(__name__)


class EventWriter:
    """Appends schema-compliant events to a JSONL file, thread-safely."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock = threading.Lock()
        self._count = 0

    def write(self, event: dict) -> None:
        """Append one event as a JSON line. Safe to call from multiple threads."""
        with self._lock:
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event) + "\n")
                self._count += 1
            except Exception:
                log.exception("EventWriter: failed to write event")

    def close(self) -> None:
        log.info("EventWriter: wrote %d total events → %s", self._count, self.path)

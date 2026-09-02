"""
modules/integration/tamper_adapter.py
Standalone tamper-detection adapter — no dependency on tamper_detect/config.py,
so it does not collide with face_recognition/config.py in sys.modules.
Mirrors TamperDetector.check_frame() logic exactly; only the __init__ is changed
to accept explicit parameters instead of importing a local config module.
"""
import logging
from datetime import datetime, timezone

import cv2

log = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TamperAdapter:
    """
    Detects camera blackout and freeze events, frame-by-frame.

    Mirrors modules/tamper_detect/tamper_detector.py — logic unchanged,
    parameters accepted explicitly so the orchestrator can configure it
    without triggering a conflicting 'import config'.
    """

    def __init__(
        self,
        fps: float = 30,
        camera_id: str = "cam_01",
        blackout_brightness: float = 10,
        blackout_variance: float = 100,
        freeze_threshold: float = 1.0,
        freeze_duration: float = 3,
        recovery_frames: int = 10,
    ):
        self.camera_id = camera_id
        self.blackout_brightness = blackout_brightness
        self.blackout_variance = blackout_variance
        self.freeze_threshold = freeze_threshold
        self.freeze_frames = int(fps * freeze_duration)
        self.recovery_frames = recovery_frames

        self.previous_frame = None
        self.freeze_count = 0
        self.tamper_active = False
        self.recovery_count = 0

    def process_frame(self, frame, frame_idx: int) -> list:
        """Return list of schema-compliant events (0 or 1 per call)."""
        events = []
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean())
            variance = float(gray.var())
            diff_score = 0.0

            # ── Freeze check ──────────────────────────────────────────────
            if self.previous_frame is not None:
                diff = cv2.absdiff(self.previous_frame, gray)
                diff_score = float(diff.mean())
                if diff_score < self.freeze_threshold:
                    self.freeze_count += 1
                else:
                    self.freeze_count = 0
            self.previous_frame = gray.copy()

            # ── Blackout / freeze decision ─────────────────────────────────
            blackout = (
                brightness < self.blackout_brightness
                and variance < self.blackout_variance
            )
            freeze = self.freeze_count >= self.freeze_frames

            tamper_type = None
            confidence = 0.0

            if blackout:
                tamper_type = "blackout"
                bs = max(0.0, 1.0 - brightness / self.blackout_brightness)
                vs = max(0.0, 1.0 - variance / self.blackout_variance)
                confidence = (bs + vs) / 2
            elif freeze:
                tamper_type = "freeze"
                confidence = max(0.0, 1.0 - diff_score / self.freeze_threshold)

            confidence = min(1.0, max(0.0, confidence))

            # ── Emit event on first detection; emit recovery event ─────────
            if tamper_type is not None:
                self.recovery_count = 0
                if not self.tamper_active:
                    self.tamper_active = True
                    events.append({
                        "event_type": "tamper",
                        "timestamp": _now(),
                        "camera_id": self.camera_id,
                        "bbox": [],
                        "confidence": round(confidence, 2),
                        "extra": {
                            "tamper_type": tamper_type,
                            "brightness": round(brightness, 2),
                            "variance": round(variance, 2),
                            "frame_difference": round(diff_score, 2),
                            "frame": frame_idx,
                        },
                    })
            else:
                if self.tamper_active:
                    self.recovery_count += 1
                    if self.recovery_count >= self.recovery_frames:
                        self.tamper_active = False
                        self.recovery_count = 0
                        events.append({
                            "event_type": "tamper_recovery",
                            "timestamp": _now(),
                            "camera_id": self.camera_id,
                            "bbox": [],
                            "confidence": 1.0,
                            "extra": {"frame": frame_idx},
                        })
        except Exception:
            log.exception("TamperAdapter failed on frame %d", frame_idx)
        return events

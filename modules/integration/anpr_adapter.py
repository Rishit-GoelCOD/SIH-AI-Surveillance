"""
modules/integration/anpr_adapter.py
Wraps PlateReader (YOLO detection + Tesseract OCR) for per-frame use
and adds the schema-compliant event emission that was missing from the
original anpr module.
"""
import logging
import os
import sys
from datetime import datetime, timezone

log = logging.getLogger(__name__)

# ── Path setup ────────────────────────────────────────────────────────────────
_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
_ANPR_DIR = os.path.join(_ROOT, "modules", "anpr")
if _ANPR_DIR not in sys.path:
    sys.path.insert(0, _ANPR_DIR)

# NOTE: PlateReader imports are done lazily inside AnprAdapter.__init__
# so a missing pytesseract install only disables ANPR, not the whole orchestrator.


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AnprAdapter:
    """
    Runs plate detection + OCR on a frame and returns schema-compliant events.
    Skip frames where "NOT READ" — only emit events for successfully decoded plates.
    """

    def __init__(
        self,
        weights_path: str,
        device: str = "cpu",
        camera_id: str = "cam_04",
    ):
        # Lazy imports — pytesseract is optional
        from detector import PlateReader
        from plate_format import plate_quality_label
        self._plate_quality_label = plate_quality_label

        self.camera_id = camera_id
        self.reader = PlateReader(weights_path, device=device)
        log.info("AnprAdapter: model loaded from %s", weights_path)

    def process_frame(self, frame, frame_idx: int) -> list:
        events = []
        try:
            detections = self.reader.read_plate(frame)
        except Exception:
            log.exception("AnprAdapter: OCR failed on frame %d", frame_idx)
            return events

        for det in detections:
            plate_number = det["number"]
            if plate_number == "NOT READ":
                continue  # skip unreadable crops

            x1, y1, x2, y2 = det["box"]
            quality = self._plate_quality_label(plate_number)

            events.append({
                "event_type": "anpr",
                "timestamp":  _now(),
                "camera_id":  self.camera_id,
                "bbox":       [x1, y1, x2, y2],
                "confidence": float(det["detection_confidence"]),
                "extra": {
                    "plate_number": plate_number,
                    "format_valid": quality == "format-valid",
                    "format_label": quality,
                    "frame":        frame_idx,
                },
            })
        return events

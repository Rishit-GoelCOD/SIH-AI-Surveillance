"""
modules/integration/lowlight_adapter.py
Wraps modules/lowlight_enhance/enhance.py for per-frame use.
Returns (enhanced_frame, events_list) so the orchestrator can feed
the brightened frame to downstream modules.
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
_LL_DIR = os.path.join(_ROOT, "modules", "lowlight_enhance")
if _LL_DIR not in sys.path:
    sys.path.insert(0, _LL_DIR)

from enhance import enhance_frame, is_low_light  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LowlightAdapter:
    """
    Checks every frame for low-light conditions.
    If dark, enhances the frame and emits a low_light event.
    Returns the (possibly enhanced) frame so downstream modules
    receive a brighter image.
    """

    def __init__(self, camera_id: str = "cam_03", brightness_threshold: int = 80):
        self.camera_id = camera_id
        self.threshold = brightness_threshold

    def process_frame(self, frame, frame_idx: int):
        """Returns (frame, events).  frame may be enhanced if dark."""
        events = []
        try:
            dark, brightness_before = is_low_light(frame, self.threshold)
            if dark:
                enhanced = enhance_frame(frame)
                _, brightness_after = is_low_light(enhanced, self.threshold)
                confidence = min(
                    1.0,
                    (self.threshold - brightness_before) / max(self.threshold, 1)
                )
                events.append({
                    "event_type": "low_light",
                    "timestamp": _now(),
                    "camera_id": self.camera_id,
                    "bbox": [],
                    "confidence": round(confidence, 2),
                    "extra": {
                        "brightness_before": round(float(brightness_before), 2),
                        "brightness_after": round(float(brightness_after), 2),
                        "frame": frame_idx,
                    },
                })
                return enhanced, events
        except Exception:
            log.exception("LowlightAdapter failed on frame %d", frame_idx)
        return frame, events

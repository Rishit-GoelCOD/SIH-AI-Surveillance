"""
modules/integration/face_adapter.py
Wraps InsightFace detection + recognition pipeline for per-frame use.
"""
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

log = logging.getLogger(__name__)

# ── Path setup ────────────────────────────────────────────────────────────────
_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
_FR_DIR = os.path.join(_ROOT, "modules", "face_recognition")
if _FR_DIR not in sys.path:
    sys.path.insert(0, _FR_DIR)

# NOTE: insightface imports are done lazily inside FaceAdapter.__init__
# so that a missing insightface package only disables face_recognition,
# not the entire orchestrator.


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FaceAdapter:
    """
    Detects and recognises faces against an enrolled watchlist.
    Uses cooldown deduplication so the same person is not logged every frame.
    Gracefully handles an empty/missing watchlist (logs a warning, emits no events).
    Raises ImportError at __init__ time if insightface is not installed
    (orchestrator's try/except will disable this module cleanly).
    """

    def __init__(self, camera_id: str = "cam_01"):
        # Lazy imports — insightface is optional; missing it disables this module only
        from model_loader import get_face_app          # noqa: E402
        from enrollment import build_watchlist_index   # noqa: E402
        from recognition import match_face             # noqa: E402
        from config import COOLDOWN_SECONDS            # noqa: E402

        self._match_face = match_face
        self._cooldown = COOLDOWN_SECONDS

        self.camera_id = camera_id
        self.face_app = get_face_app()
        self._last_logged: dict = defaultdict(float)

        try:
            self.watchlist = build_watchlist_index(use_cache=True)
            log.info("FaceAdapter: enrolled %d identities: %s",
                     len(self.watchlist), list(self.watchlist.keys()))
        except (FileNotFoundError, RuntimeError) as e:
            log.warning("FaceAdapter: no watchlist found (%s) — will detect but not match", e)
            self.watchlist = {}

    def process_frame(self, frame, frame_idx: int) -> list:
        events = []
        try:
            faces = self.face_app.get(frame)
        except Exception:
            log.exception("FaceAdapter: detection failed on frame %d", frame_idx)
            return events

        now = time.time()
        for face in faces:
            bbox = face.bbox.tolist()
            conf = float(getattr(face, "det_score", 1.0))
            emb  = face.normed_embedding

            if self.watchlist:
                name, score, authorized = self._match_face(emb, self.watchlist)
            else:
                name, score, authorized = "Unknown", 0.0, False

            if now - self._last_logged[name] >= self._cooldown:
                self._last_logged[name] = now
                events.append({
                    "event_type": "face_match",
                    "timestamp":  _now(),
                    "camera_id":  self.camera_id,
                    "bbox":       [round(float(v), 2) for v in bbox],
                    "confidence": round(conf, 4),
                    "extra": {
                        "matched_name":     name,
                        "similarity_score": round(float(score), 4),
                        "is_authorized":    bool(authorized),
                    },
                })
        return events

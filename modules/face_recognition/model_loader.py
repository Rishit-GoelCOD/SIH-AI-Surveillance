"""
model_loader.py
Cached InsightFace FaceAnalysis instance with GPU → CPU fallback.
"""

import logging
from insightface.app import FaceAnalysis
from config import INSIGHTFACE_MODEL_PACK, DETECTION_SIZE, CTX_ID

logger = logging.getLogger(__name__)
_face_app = None


def get_face_app() -> FaceAnalysis:
    """
    Returns a lazily-initialized, cached FaceAnalysis instance.
    Tries CUDAExecutionProvider first, falls back to CPU if unavailable.
    """
    global _face_app
    if _face_app is not None:
        return _face_app

    providers_to_try = [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]

    last_error = None
    for providers in providers_to_try:
        try:
            app = FaceAnalysis(name=INSIGHTFACE_MODEL_PACK, providers=providers)
            ctx_id = CTX_ID if "CUDAExecutionProvider" in providers else -1
            app.prepare(ctx_id=ctx_id, det_size=DETECTION_SIZE)
            logger.info("InsightFace loaded | providers=%s | ctx_id=%s", providers, ctx_id)
            _face_app = app
            return _face_app
        except Exception as exc:
            last_error = exc
            logger.warning("Provider %s failed: %s", providers, exc)

    raise RuntimeError(f"Could not initialize InsightFace. Last error: {last_error}")

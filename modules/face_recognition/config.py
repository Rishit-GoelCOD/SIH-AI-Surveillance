"""
config.py
Central configuration for Module 2: Face Detection & Recognition.
All settings can be overridden via environment variables at deploy time.
"""

import os

# ---------------------------------------------------------------------------
# Locked camera ID registry — team standard
# ---------------------------------------------------------------------------
CAMERA_REGISTRY = {
    "cam_01": "daytime crossing",
    "cam_02": "loitering",
    "cam_03": "night/low-light",
    "cam_04": "vehicles/plates",
    "cam_05": "camera covered",
    "cam_06": "camera movement",
}


def validate_camera_id(camera_id: str) -> str:
    if camera_id not in CAMERA_REGISTRY:
        allowed = ", ".join(sorted(CAMERA_REGISTRY.keys()))
        raise ValueError(
            f"Invalid camera_id '{camera_id}'. Must be one of: {allowed}. "
            f"See CAMERA_REGISTRY in config.py."
        )
    return camera_id


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
WATCHLIST_DIR   = os.path.join(BASE_DIR, "watchlist")
RAW_FOOTAGE_DIR = os.path.join(BASE_DIR, "raw_footage")
OUTPUT_DIR      = os.path.join(BASE_DIR, "outputs")

VIDEO_SOURCE           = os.environ.get("VIDEO_SOURCE", os.path.join(RAW_FOOTAGE_DIR, "test_clip.mp4"))
TEST_CLIP_PATH         = VIDEO_SOURCE
ANNOTATED_VIDEO_PATH   = os.path.join(OUTPUT_DIR, "output_annotated.mp4")
EVENTS_JSON_PATH       = os.path.join(OUTPUT_DIR, "events.json")
EMBEDDINGS_CACHE_PATH  = os.path.join(OUTPUT_DIR, "watchlist_embeddings.npz")

# ---------------------------------------------------------------------------
# Camera / event metadata
# ---------------------------------------------------------------------------
CAMERA_ID = validate_camera_id(os.environ.get("CAMERA_ID", "cam_01"))

# ---------------------------------------------------------------------------
# Recognition parameters
# IMPROVEMENT: threshold raised from 0.5 → 0.65 to reduce false positives.
# Lower = more matches but more wrong matches.
# Higher = fewer matches but more accurate when it does match.
# ---------------------------------------------------------------------------
SIMILARITY_THRESHOLD = float(os.environ.get("SIMILARITY_THRESHOLD", "0.65"))

# IMPROVEMENT: cooldown stops the same person logging hundreds of duplicate
# events while they stand in front of the camera. Each identity is re-logged
# at most once every COOLDOWN_SECONDS.
COOLDOWN_SECONDS = float(os.environ.get("COOLDOWN_SECONDS", "3.0"))

# None = everyone enrolled is authorized. Set e.g. {"Harshit", "Priya"} to restrict.
AUTHORIZED_NAMES = None

# ---------------------------------------------------------------------------
# InsightFace model settings
# ---------------------------------------------------------------------------
INSIGHTFACE_MODEL_PACK = "buffalo_l"
DETECTION_SIZE         = (640, 640)
CTX_ID                 = 0  # 0 = first GPU. Falls back to CPU automatically.

# ---------------------------------------------------------------------------
# Video / inference settings
# ---------------------------------------------------------------------------
# IMPROVEMENT: FRAME_SKIP=3 by default. Process every 3rd frame —
# frames in between still go into the output video, just without detection.
# This triples effective throughput without meaningfully hurting accuracy.
FRAME_SKIP           = int(os.environ.get("FRAME_SKIP", "3"))
EVENT_FLUSH_INTERVAL = int(os.environ.get("EVENT_FLUSH_INTERVAL", "25"))
DRAW_LANDMARKS       = False

# Supported reference image extensions
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# IMPROVEMENT: how many frames to sample per person during enrollment.
# More frames = more robust average embedding.
ENROLLMENT_FRAMES_PER_PERSON = int(os.environ.get("ENROLLMENT_FRAMES_PER_PERSON", "5"))

"""
main.py
Module 2: Face Detection & Recognition — end-to-end pipeline for saved video files.

Improvements in this version:
  - FRAME_SKIP=3 by default (3x faster, process every 3rd frame)
  - Cooldown deduplication (same person re-logs at most once per COOLDOWN_SECONDS)
  - Raised similarity threshold (0.65) to reduce false positives
  - Per-frame fault isolation (one bad frame can't kill the whole run)
  - Graceful SIGINT/SIGTERM shutdown with final flush
  - Atomic events.json writes (no half-written files)
  - Periodic mid-run flush (don't lose data on crash)

For LIVE/real-time video → use live_inference.py instead.

Usage:
    python main.py                            # uses defaults from config.py
    python main.py --camera-id cam_02 --video raw_footage/test_clip.mp4
"""

import argparse
import logging
import signal
import time
from collections import defaultdict

import cv2

from config import (
    CAMERA_ID,
    CAMERA_REGISTRY,
    TEST_CLIP_PATH,
    ANNOTATED_VIDEO_PATH,
    EVENTS_JSON_PATH,
    FRAME_SKIP,
    EVENT_FLUSH_INTERVAL,
    COOLDOWN_SECONDS,
    validate_camera_id,
)
from enrollment import build_watchlist_index
from event_logger import EventLogger
from model_loader import get_face_app
from recognition import match_face
from visualization import draw_face_annotation, draw_frame_metadata

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

_shutdown_requested = False


def _handle_shutdown_signal(signum, frame):
    global _shutdown_requested
    logger.info("Signal %s received — finishing current frame then shutting down.", signum)
    _shutdown_requested = True


def run_pipeline(video_path: str = TEST_CLIP_PATH, camera_id: str = CAMERA_ID) -> None:
    camera_id = validate_camera_id(camera_id)
    logger.info("Module 2 starting | camera=%s (%s)", camera_id, CAMERA_REGISTRY[camera_id])

    signal.signal(signal.SIGINT,  _handle_shutdown_signal)
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)

    # ---------------------------------------------------------------
    # 1. Enrollment
    # ---------------------------------------------------------------
    logger.info("Building watchlist index...")
    watchlist_index = build_watchlist_index(use_cache=False)
    logger.info("Enrolled %d identities: %s", len(watchlist_index), list(watchlist_index.keys()))

    # ---------------------------------------------------------------
    # 2. Video I/O setup
    # ---------------------------------------------------------------
    face_app = get_face_app()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info("Video: %dx%d @ %.1f FPS | %d total frames | processing every %dth frame",
                width, height, fps, total, FRAME_SKIP)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(ANNOTATED_VIDEO_PATH, fourcc, fps, (width, height))
    event_logger = EventLogger(output_path=EVENTS_JSON_PATH, camera_id=camera_id)

    # ---------------------------------------------------------------
    # 3. Frame loop
    # ---------------------------------------------------------------
    frame_idx    = 0
    detected     = 0
    matched      = 0
    start_time   = time.time()

    # IMPROVEMENT: cooldown tracker — each name maps to the last time it was logged.
    # Prevents flooding events.json with hundreds of identical records when a
    # person stands in front of the camera for several seconds.
    last_logged: dict = defaultdict(float)

    try:
        while True:
            if _shutdown_requested:
                logger.info("Shutdown requested — stopping after frame %d.", frame_idx)
                break

            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % FRAME_SKIP == 0:
                try:
                    faces = face_app.get(frame)
                except Exception:
                    logger.exception("Detection failed on frame %d — skipping.", frame_idx)
                    faces = []

                timestamp = event_logger._now_iso8601()
                now       = time.time()

                for face in faces:
                    detected += 1
                    bbox           = face.bbox.tolist()
                    det_confidence = float(getattr(face, "det_score", 1.0))
                    embedding      = face.normed_embedding

                    matched_name, similarity_score, is_authorized = match_face(
                        embedding, watchlist_index
                    )

                    # IMPROVEMENT: cooldown deduplication
                    if now - last_logged[matched_name] >= COOLDOWN_SECONDS:
                        event_logger.log_face_event(
                            bbox=bbox,
                            confidence=det_confidence,
                            matched_name=matched_name,
                            similarity_score=similarity_score,
                            is_authorized=is_authorized,
                            timestamp=timestamp,
                        )
                        last_logged[matched_name] = now

                    if matched_name != "Unknown":
                        matched += 1

                    draw_face_annotation(frame, bbox, matched_name, similarity_score, is_authorized)

                draw_frame_metadata(frame, camera_id, timestamp)

            writer.write(frame)
            frame_idx += 1
            event_logger.maybe_flush(EVENT_FLUSH_INTERVAL)

            if frame_idx % 50 == 0:
                elapsed = time.time() - start_time
                fps_eff = frame_idx / elapsed if elapsed > 0 else 0
                logger.info(
                    "Frame %d/%d | %.1f FPS effective | %d faces detected | %d matched",
                    frame_idx, total, fps_eff, detected, matched,
                )

    finally:
        cap.release()
        writer.release()
        event_logger.flush()

    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("DONE | %d frames in %.1fs | %.1f FPS effective",
                frame_idx, elapsed, frame_idx / elapsed if elapsed > 0 else 0)
    logger.info("Faces detected : %d", detected)
    logger.info("Named matches  : %d", matched)
    logger.info("Unknown        : %d", detected - matched)
    logger.info("Events logged  : %d", len(event_logger._buffer))
    logger.info("Annotated video: %s", ANNOTATED_VIDEO_PATH)
    logger.info("Event log      : %s", EVENTS_JSON_PATH)
    logger.info("=" * 60)


def _parse_args():
    p = argparse.ArgumentParser(description="Module 2: Face Detection & Recognition")
    p.add_argument("--camera-id", default=CAMERA_ID, choices=sorted(CAMERA_REGISTRY.keys()))
    p.add_argument("--video", default=TEST_CLIP_PATH,
                   help="Path to video file or rtsp://... stream URL.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(video_path=args.video, camera_id=args.camera_id)

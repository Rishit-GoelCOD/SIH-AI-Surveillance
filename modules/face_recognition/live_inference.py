"""
live_inference.py
Real-time face detection & recognition from a LIVE source.

Sources supported:
  0, 1, 2 ...     local webcam index  (run on your OWN machine, not Colab)
  rtsp://...      IP camera RTSP stream (works from Colab too)
  http://...      MJPEG HTTP stream
  file path       simulate live from a saved video (loops until interrupted)

Key differences vs. main.py (saved video):
  - Open-ended loop (no "end of file")
  - Background thread always serves the NEWEST frame, so slow inference
    doesn't cause you to fall behind the live feed
  - cv2.imshow live preview window (skip with --headless on a server)
  - Cooldown deduplication on event logging
  - Same locked camera_id standard, same events.json schema

Usage:
    # Local webcam (YOUR machine, not Colab)
    python live_inference.py --camera-id cam_01 --source 0

    # RTSP camera (works from Colab)
    python live_inference.py --camera-id cam_01 --source rtsp://192.168.1.50:554/stream1

    # Simulate live in Colab using a saved file
    python live_inference.py --camera-id cam_01 --source raw_footage/test_clip.mp4 --headless

Press 'q' in the video window to quit (non-headless). Or interrupt the cell (Colab).
"""

import argparse
import logging
import queue
import signal
import threading
import time
from collections import defaultdict

import cv2

from config import (
    CAMERA_ID,
    CAMERA_REGISTRY,
    EVENTS_JSON_PATH,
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
    logger.info("Signal %s — shutting down cleanly...", signum)
    _shutdown_requested = True


class LiveFrameReader:
    """
    Reads frames in a background thread and always exposes the NEWEST one.

    Without this, if inference takes 300ms per frame but the camera sends
    frames at 30fps, OpenCV's buffer fills up and you end up processing
    frames that are seconds old — "time-traveling" instead of being live.
    This reader discards stale buffered frames and only ever hands the
    detector the most recent one available.
    """

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open source: {source}")
        self._queue      = queue.Queue(maxsize=1)
        self._stop_flag  = threading.Event()
        self._thread     = threading.Thread(target=self._reader_loop, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _reader_loop(self):
        while not self._stop_flag.is_set():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.1)
                continue
            # Drop stale frame, keep only newest
            if not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put(frame)

    def read(self, timeout: float = 2.0):
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def release(self):
        self._stop_flag.set()
        self._thread.join(timeout=2.0)
        self.cap.release()


def run_live(source, camera_id: str = CAMERA_ID, headless: bool = False) -> None:
    camera_id = validate_camera_id(camera_id)
    logger.info("LIVE Module 2 | camera=%s (%s) | source=%s | headless=%s",
                camera_id, CAMERA_REGISTRY[camera_id], source, headless)

    signal.signal(signal.SIGINT,  _handle_shutdown_signal)
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)

    logger.info("Building watchlist (use_cache=True — delete outputs/watchlist_embeddings.npz to re-enroll)...")
    watchlist_index = build_watchlist_index(use_cache=True)
    logger.info("Enrolled identities: %s", list(watchlist_index.keys()))

    face_app     = get_face_app()
    reader       = LiveFrameReader(source).start()
    event_logger = EventLogger(output_path=EVENTS_JSON_PATH, camera_id=camera_id)
    last_logged  = defaultdict(float)

    frame_count  = 0
    detected     = 0
    matched      = 0
    last_fps_log = time.time()

    logger.info("Live loop started. Press 'q' in the video window to quit (if not headless).")

    try:
        while not _shutdown_requested:
            frame = reader.read(timeout=2.0)
            if frame is None:
                logger.warning("No frame received in 2s — stream may have stalled.")
                continue

            try:
                faces = face_app.get(frame)
            except Exception:
                logger.exception("Detection failed on a live frame — skipping.")
                faces = []

            timestamp = event_logger._now_iso8601()
            now       = time.time()

            for face in faces:
                detected      += 1
                bbox           = face.bbox.tolist()
                det_confidence = float(getattr(face, "det_score", 1.0))
                embedding      = face.normed_embedding

                matched_name, similarity_score, is_authorized = match_face(
                    embedding, watchlist_index
                )

                # Cooldown deduplication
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
                        logger.info(
                            "MATCH: %s | score=%.2f | cam=%s",
                            matched_name, similarity_score, camera_id,
                        )
                    else:
                        logger.info(
                            "UNKNOWN face detected | best_score=%.2f | cam=%s",
                            similarity_score, camera_id,
                        )

                draw_face_annotation(frame, bbox, matched_name, similarity_score, is_authorized)

            draw_frame_metadata(frame, camera_id, timestamp)
            event_logger.maybe_flush(EVENT_FLUSH_INTERVAL)

            if not headless:
                cv2.imshow(f"Live — {camera_id} ({CAMERA_REGISTRY[camera_id]})", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("'q' pressed — stopping.")
                    break

            frame_count += 1

            if time.time() - last_fps_log > 5:
                logger.info(
                    "Live stats | frames=%d | detected=%d | matched=%d | unknown=%d",
                    frame_count, detected, matched, detected - matched,
                )
                last_fps_log = time.time()

    finally:
        reader.release()
        if not headless:
            cv2.destroyAllWindows()
        event_logger.flush()
        logger.info(
            "Stopped | frames=%d | events logged=%d | event log -> %s",
            frame_count, len(event_logger._buffer), EVENTS_JSON_PATH,
        )


def _parse_args():
    p = argparse.ArgumentParser(description="Module 2: LIVE face detection & recognition")
    p.add_argument("--camera-id", default=CAMERA_ID, choices=sorted(CAMERA_REGISTRY.keys()))
    p.add_argument("--source", required=True,
                   help="Webcam index (0), RTSP URL, or video file path.")
    p.add_argument("--headless", action="store_true",
                   help="Skip cv2.imshow (use on servers / Colab).")
    return p.parse_args()


if __name__ == "__main__":
    args   = _parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    run_live(source=source, camera_id=args.camera_id, headless=args.headless)

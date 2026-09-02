"""
modules/integration/pose_adapter.py
Pose-based suspicious activity detection using YOLOv8-pose.

Uses ultralytics YOLOv8n-pose (auto-downloaded ~6 MB on first run) instead of
MediaPipe, avoiding the mediapipe/protobuf version conflict entirely.

Detects:
  - Loitering: person stays in one spot longer than dwell_threshold_sec
  - Suspicious posture: pose height/width ratio below threshold (crouching)
  - Dangerous objects: optional weapon ONNX scan (if weapon_detector.onnx present)
"""
import logging
import os
import sys
import time
from datetime import datetime, timezone

import cv2

log = logging.getLogger(__name__)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
_POSE_DIR      = os.path.join(_ROOT, "modules", "pose_suspicious")
_WEAPON_MODEL  = os.path.join(_POSE_DIR, "weapon_detector.onnx")
_YOLO_POSE_MODEL = "yolov8n-pose.pt"   # auto-downloaded by ultralytics on first run

DANGEROUS_CLASSES = {"guns", "knife"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _PersonTracker:
    """Tracks dwell time and movement for a single person bounding box."""
    def __init__(self, movement_tolerance: int = 40):
        self.last_center = None
        self.still_since = None
        self.tolerance   = movement_tolerance

    def update(self, cx: float, cy: float) -> float:
        now = time.time()
        if self.last_center is None:
            self.last_center = (cx, cy)
            self.still_since = now
            return 0.0
        dx = abs(cx - self.last_center[0])
        dy = abs(cy - self.last_center[1])
        if dx > self.tolerance or dy > self.tolerance:
            self.still_since = now
            self.last_center = (cx, cy)
            return 0.0
        self.last_center = (cx, cy)
        return now - self.still_since


class PoseAdapter:
    """
    Per-frame pose analysis using YOLOv8n-pose (no mediapipe dependency).
    Auto-downloads yolov8n-pose.pt on first run (~6 MB).
    """

    def __init__(
        self,
        camera_id: str = "cam_02",
        dwell_threshold_sec: float = 8.0,
        movement_tolerance_px: int = 40,
        posture_ratio_threshold: float = 1.0,
        weapon_scan_interval: int = 2,
        enable_weapon: bool = True,
    ):
        from ultralytics import YOLO

        self.camera_id               = camera_id
        self.dwell_threshold         = dwell_threshold_sec
        self.posture_ratio_threshold = posture_ratio_threshold
        self.weapon_scan_interval    = weapon_scan_interval
        self.alerted                 = False

        # Per-track dwell trackers (keyed by YOLO track_id)
        self._trackers: dict[int, _PersonTracker] = {}

        # ── Pose model ────────────────────────────────────────────────────
        self._pose_model = YOLO(_YOLO_POSE_MODEL)
        log.info("PoseAdapter: yolov8n-pose loaded")

        # ── Optional weapon detector ──────────────────────────────────────
        self._weapon_model = None
        self.enable_weapon = enable_weapon and os.path.exists(_WEAPON_MODEL)
        if self.enable_weapon:
            try:
                self._weapon_model = YOLO(_WEAPON_MODEL, task="detect")
                log.info("PoseAdapter: weapon model loaded")
            except Exception:
                log.warning("PoseAdapter: weapon model failed — disabled")
                self.enable_weapon = False

    def _get_tracker(self, track_id: int) -> _PersonTracker:
        if track_id not in self._trackers:
            self._trackers[track_id] = _PersonTracker()
        return self._trackers[track_id]

    def _scan_weapons(self, frame, person_bbox):
        if not self.enable_weapon or self._weapon_model is None:
            return None
        try:
            results = self._weapon_model(frame, verbose=False)[0]
            for box in results.boxes:
                cls_name = self._weapon_model.names[int(box.cls[0])]
                conf     = float(box.conf[0])
                if cls_name in DANGEROUS_CLASSES and conf >= 0.25:
                    ox1, oy1, ox2, oy2 = [int(v) for v in box.xyxy[0].tolist()]
                    px1, py1, px2, py2 = person_bbox
                    if not (ox2 < px1 or px2 < ox1 or oy2 < py1 or py2 < oy1):
                        return cls_name
        except Exception:
            log.exception("PoseAdapter: weapon scan failed")
        return None

    def process_frame(self, frame, frame_idx: int) -> list:
        events = []
        try:
            results = self._pose_model.track(
                frame,
                persist=True,
                verbose=False,
                classes=[0],   # person only
                conf=0.40,
            )
        except Exception:
            log.exception("PoseAdapter: inference failed on frame %d", frame_idx)
            return events

        result = results[0] if results else None
        if result is None or result.boxes is None:
            return events

        boxes    = result.boxes.xyxy.cpu().tolist()
        confs    = result.boxes.conf.cpu().tolist()
        track_ids = (
            result.boxes.id.int().cpu().tolist()
            if result.boxes.id is not None
            else list(range(len(boxes)))
        )

        # Optional keypoints for posture ratio
        kpts = result.keypoints.xy.cpu().tolist() if result.keypoints is not None else None

        for i, (bbox, conf, tid) in enumerate(zip(boxes, confs, track_ids)):
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            tracker = self._get_tracker(tid)
            dwell   = tracker.update(cx, cy)

            # Posture ratio from bounding box (fallback) or keypoints
            height = max(y2 - y1, 1)
            width  = max(x2 - x1, 1)
            posture_ratio = height / width

            # Refine using shoulder/ankle keypoints if available
            if kpts and i < len(kpts):
                pts = kpts[i]
                # COCO keypoints: 5=left_shoulder,6=right_shoulder,15=left_ankle,16=right_ankle
                try:
                    shoulders = [pts[5], pts[6]]
                    ankles    = [pts[15], pts[16]]
                    valid_s = [p for p in shoulders if p[0] > 0 or p[1] > 0]
                    valid_a = [p for p in ankles    if p[0] > 0 or p[1] > 0]
                    if valid_s and valid_a:
                        top_y    = min(p[1] for p in valid_s)
                        bottom_y = max(p[1] for p in valid_a)
                        left_x   = min(p[0] for p in valid_s + valid_a)
                        right_x  = max(p[0] for p in valid_s + valid_a)
                        kh = max(bottom_y - top_y, 1)
                        kw = max(right_x  - left_x, 1)
                        posture_ratio = kh / kw
                except (IndexError, TypeError):
                    pass

            is_loitering       = dwell >= self.dwell_threshold
            is_suspicious_pose = posture_ratio < self.posture_ratio_threshold

            weapon = None
            if frame_idx % self.weapon_scan_interval == 0:
                weapon = self._scan_weapons(frame, [x1, y1, x2, y2])

            should_alert = is_loitering or is_suspicious_pose or (weapon is not None)
            if should_alert:
                events.append({
                    "event_type": "suspicious_pose",
                    "timestamp":  _now(),
                    "camera_id":  self.camera_id,
                    "bbox":       [x1, y1, x2, y2],
                    "confidence": round(float(conf), 2),
                    "extra": {
                        "track_id":                  tid,
                        "dwell_time_sec":             round(dwell, 1),
                        "posture_ratio":              round(posture_ratio, 2),
                        "suspicious_posture":         is_suspicious_pose,
                        "carrying_dangerous_object":  weapon is not None,
                        "dangerous_object_type":      weapon,
                        "frame":                      frame_idx,
                    },
                })

        # Prune stale trackers
        active = set(track_ids)
        for tid in list(self._trackers):
            if tid not in active:
                del self._trackers[tid]

        return events

    def close(self):
        pass  # ultralytics YOLO has no explicit close

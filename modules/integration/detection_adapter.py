"""
modules/integration/detection_adapter.py
Wraps YOLO + ByteTrack + VirtualFence + LoiteringDetector + CrowdingDetector
for per-frame use by the orchestrator.

Calls model.track(source=frame, persist=True) so YOLO maintains track IDs
across frames even though we feed frames one at a time.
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
_DT_DIR = os.path.join(_ROOT, "modules", "detection_tracking")
_MOD_DIR = os.path.join(_ROOT, "modules")

for _p in (_DT_DIR, _MOD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fence import VirtualFence                          # noqa: E402
from behavior.loitering import LoiteringDetector        # noqa: E402
from behavior.crowding import CrowdingDetector          # noqa: E402
from ultralytics import YOLO                            # noqa: E402

_TRACKER_YAML = os.path.join(_DT_DIR, "trackers", "bytetrack_custom.yaml")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iou(box1, box2) -> float:
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


class DetectionAdapter:
    """
    Per-frame YOLOv8 tracking with virtual fence, loitering and crowding detection.
    Maintains stateful tracker IDs, fence crossing history, and behaviour detectors.
    """

    MIN_CONF = 0.30
    DUP_WINDOW = 15
    DUP_IOU = 0.50

    def __init__(
        self,
        model_path: str,
        device: str,
        confidence: float,
        classes: list,
        camera_id: str,
        fence_point1: tuple,
        fence_point2: tuple,
        fps: float = 30,
    ):
        self.camera_id = camera_id
        self.device = device
        self.confidence = confidence
        self.classes = classes

        self.model = YOLO(model_path)
        self.fence = VirtualFence(fence_point1, fence_point2)
        self.loitering = LoiteringDetector(fps=fps)
        self.crowding = CrowdingDetector(fps=fps)

        self._recent_crossings: list = []

    def process_frame(self, frame, frame_idx: int) -> list:
        """Returns list of schema-compliant events."""
        events = []

        try:
            results = self.model.track(
                source=frame,
                tracker=_TRACKER_YAML,
                device=self.device,
                persist=True,
                classes=self.classes,
                conf=self.confidence,
                imgsz=768,
                verbose=False,
            )
        except Exception:
            log.exception("YOLO track failed on frame %d", frame_idx)
            return events

        result = results[0] if results else None
        if result is None or result.boxes is None or result.boxes.id is None:
            return events

        boxes     = result.boxes.xyxy.cpu().tolist()
        confs     = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.int().cpu().tolist()
        track_ids = result.boxes.id.int().cpu().tolist()

        tracked_objects = []
        for bbox, conf, cls_id, tid in zip(boxes, confs, class_ids, track_ids):
            x1, y1, x2, y2 = bbox
            centroid = [(x1 + x2) / 2, (y1 + y2) / 2]
            obj = {
                "track_id":   tid,
                "bbox":       [x1, y1, x2, y2],
                "confidence": conf,
                "class_id":   cls_id,
                "class_name": self.model.names[cls_id],
                "centroid":   centroid,
            }
            tracked_objects.append(obj)

            # ── Loitering ──────────────────────────────────────────────────
            loit = self.loitering.update(tid, centroid, frame_idx)
            if loit:
                events.append({
                    "event_type": "loitering",
                    "timestamp":  _now(),
                    "camera_id":  self.camera_id,
                    "bbox":       [x1, y1, x2, y2],
                    "confidence": conf,
                    "extra": {
                        "track_id":         tid,
                        "class":            obj["class_name"],
                        "duration_seconds": loit["duration"],
                        "movement_pixels":  loit["movement"],
                        "frame":            frame_idx,
                    },
                })

            # ── Virtual fence ──────────────────────────────────────────────
            direction = self.fence.check_crossing(tid, centroid, frame_idx)
            if direction and conf >= self.MIN_CONF:
                cur_box = [x1, y1, x2, y2]
                dup = any(
                    0 <= frame_idx - p["frame"] <= self.DUP_WINDOW
                    and _iou(cur_box, p["bbox"]) >= self.DUP_IOU
                    for p in self._recent_crossings
                )
                if not dup:
                    self._recent_crossings.append({
                        "frame": frame_idx, "bbox": cur_box,
                        "track_id": tid,
                    })
                    # Trim old crossings
                    self._recent_crossings = [
                        p for p in self._recent_crossings
                        if frame_idx - p["frame"] <= self.DUP_WINDOW
                    ]
                    events.append({
                        "event_type": "fence_cross",
                        "timestamp":  _now(),
                        "camera_id":  self.camera_id,
                        "bbox":       cur_box,
                        "confidence": conf,
                        "extra": {
                            "track_id":  tid,
                            "class":     obj["class_name"],
                            "direction": direction,
                            "frame":     frame_idx,
                        },
                    })

        # ── Crowding ───────────────────────────────────────────────────────
        crowd = self.crowding.update(tracked_objects, frame_idx)
        if crowd:
            events.append({
                "event_type": "crowding",
                "timestamp":  _now(),
                "camera_id":  self.camera_id,
                "bbox":       [],
                "confidence": 1.0,
                "extra": {
                    "person_count":   crowd["person_count"],
                    "threshold":      crowd["threshold"],
                    "duration_frames": crowd["duration_frames"],
                    "frame":          frame_idx,
                },
            })

        # Cleanup stale loitering tracks
        active_ids = [o["track_id"] for o in tracked_objects]
        self.loitering.cleanup(active_ids)

        return events

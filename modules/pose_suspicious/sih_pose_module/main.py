"""
modules/pose_suspicious/main.py
--------------------------------
Person: Lakshya
Job: Watch a video, find people, check if any of them are LOITERING
     (standing in one spot too long) or in a SUSPICIOUS POSTURE
     (crouching/lying low, e.g. near a fence).

HOW IT WORKS (plain-language steps):
1. Read the video, one frame (photo) at a time.
2. On each frame, ask MediaPipe: "is there a person here, and where
   are their body points (shoulders, hips, knees, ankles)?"
3. Draw an imaginary box around the person (a "bounding box").
4. Track how long that same person's box has stayed in roughly the
   same spot -> this is "dwell-time".
5. Check the box's height-to-width ratio -> this tells us if the
   person is standing tall (normal) or crouched/lying low (unusual).
6. If dwell-time crosses our limit AND/OR posture looks unusual,
   write a "loitering" event in the shared JSON format.
"""

import cv2
import mediapipe as mp
import time
import sys
import os

# Must be set BEFORE importing anything that uses onnxruntime (which ultralytics
# does internally). On Apple Silicon Macs, letting both MediaPipe and onnxruntime
# spin up their own multi-threaded thread pools at the same time can crash the
# whole process with a low-level "recursive_mutex lock failed" error. Forcing
# onnxruntime to use a single thread avoids that conflict, at a small speed cost.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["ORT_NUM_THREADS"] = "1"

# so we can import shared_utils.py from the shared/ folder
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "shared"))
from shared_utils import read_frames, write_event  # noqa: E402

# ----------------- SETTINGS YOU CAN TUNE -----------------
CAMERA_ID = "cam_02"                # per team's camera_id list -> cam_02 = loitering test clip
DWELL_TIME_THRESHOLD_SEC = 8        # how many seconds "still in one spot" = loitering
MOVEMENT_TOLERANCE_PX = 40          # how much the person can shift and still count as "same spot"
POSTURE_RATIO_LOW_THRESHOLD = 1.0   # height/width below this = crouching / lying (suspicious)
OUTPUT_JSON = "events.json"

# --- dangerous-object scan settings ---
ENABLE_OBJECT_SCAN = True           # set to False to turn this feature off
OBJECT_SCAN_EVERY_N_FRAMES = 2       # check nearly every frame for weapons, with a small gap to avoid a threading conflict
OBJECT_CONFIDENCE_THRESHOLD = 0.25   # how sure the model must be before we count a detection
# This uses a dedicated pretrained weapon-detection model (not general COCO), which
# recognizes exactly two classes: "guns" and "knife". Model file: weapon_detector.onnx
# (must sit in the same folder as this script).
WEAPON_MODEL_PATH = os.path.join(os.path.dirname(__file__), "weapon_detector.onnx")
DANGEROUS_OBJECT_CLASSES = {"guns", "knife"}
# -----------------------------------------------------------

mp_pose = mp.solutions.pose

# Object detector is loaded lazily (only if enabled) so the script still runs
# even if ultralytics isn't installed and ENABLE_OBJECT_SCAN is False.
_yolo_model = None


def get_object_detector():
    """
    Loads the weapon-detection model once and reuses it for every frame.
    This is a specially trained model (not the general-purpose one) that
    only recognizes "guns" and "knife" -- much more useful for this project
    than a general object detector that doesn't know what a gun looks like.
    """
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO(WEAPON_MODEL_PATH, task="detect")
    return _yolo_model


def boxes_overlap(box_a, box_b):
    """
    Simple check: do two bounding boxes overlap at all?
    Used to check if a detected dangerous object is near/on the person,
    not somewhere random in the background.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


def scan_for_dangerous_objects(frame, person_bbox):
    """
    Runs object detection on the frame and returns the name of a
    dangerous object if one is found overlapping the person's box.
    Returns None if nothing dangerous is found (or feature is off).
    """
    if not ENABLE_OBJECT_SCAN:
        return None

    model = get_object_detector()
    results = model(frame, verbose=False)[0]

    for box in results.boxes:
        class_name = model.names[int(box.cls[0])]
        confidence = float(box.conf[0])

        if class_name in DANGEROUS_OBJECT_CLASSES and confidence >= OBJECT_CONFIDENCE_THRESHOLD:
            obj_bbox = [int(v) for v in box.xyxy[0].tolist()]
            if boxes_overlap(obj_bbox, person_bbox):
                return class_name

    return None


class SimplePersonTracker:
    """
    A very simple tracker: remembers the last known position of ONE
    person and how long they've stayed near that position.
    (Good enough for a hackathon demo with one person in frame at a time.
     For multiple people, you'd run this same logic per-person with IDs —
     that's a "next phase" upgrade, not needed for today's submission.)
    """

    def __init__(self):
        self.last_center = None
        self.still_since = None

    def update(self, center):
        now = time.time()

        if self.last_center is None:
            self.last_center = center
            self.still_since = now
            return 0  # just started watching this person

        dx = abs(center[0] - self.last_center[0])
        dy = abs(center[1] - self.last_center[1])

        moved_too_much = dx > MOVEMENT_TOLERANCE_PX or dy > MOVEMENT_TOLERANCE_PX

        if moved_too_much:
            # person walked away -> reset the "how long have they been still" clock
            self.still_since = now
            self.last_center = center
            return 0

        # person is roughly still standing in the same place
        self.last_center = center
        dwell_seconds = now - self.still_since
        return dwell_seconds


def get_bbox_and_center(landmarks, frame_width, frame_height):
    """
    MediaPipe gives 33 body points, each as a fraction (0.0-1.0) of the
    frame size. This converts them into real pixel coordinates and
    finds a bounding box (smallest rectangle that contains the person).
    """
    xs = [lm.x * frame_width for lm in landmarks]
    ys = [lm.y * frame_height for lm in landmarks]

    x1, x2 = int(min(xs)), int(max(xs))
    y1, y2 = int(min(ys)), int(max(ys))

    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    width = max(x2 - x1, 1)
    height = max(y2 - y1, 1)

    return [x1, y1, x2, y2], center, height / width


def process_video(video_path):
    print(f"Loading AI models... (this can take 20-60 seconds the first time)")
    tracker = SimplePersonTracker()
    already_alerted = False  # avoid spamming the same alert every single frame
    frame_number = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        print("Models loaded. Processing video now...")

        for frame in read_frames(video_path):
            frame_number += 1
            if frame_number % 30 == 0:
                print(f"  ...processed {frame_number} frames so far")
            frame_height, frame_width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if not results.pose_landmarks:
                already_alerted = False  # person left frame, reset
                continue

            bbox, center, posture_ratio = get_bbox_and_center(
                results.pose_landmarks.landmark, frame_width, frame_height
            )

            dwell_seconds = tracker.update(center)

            is_loitering = dwell_seconds >= DWELL_TIME_THRESHOLD_SEC
            is_suspicious_posture = posture_ratio < POSTURE_RATIO_LOW_THRESHOLD

            # only scan for objects every N frames -- it's slower than pose estimation
            dangerous_object = None
            if ENABLE_OBJECT_SCAN and frame_number % OBJECT_SCAN_EVERY_N_FRAMES == 0:
                dangerous_object = scan_for_dangerous_objects(frame, bbox)

            should_alert = is_loitering or is_suspicious_posture or dangerous_object is not None
            # a detected weapon always alerts immediately, even if we already
            # raised a loitering alert for this person -- too important to suppress
            if should_alert and (not already_alerted or dangerous_object is not None):
                event = {
                    "event_type": "loitering",
                    "camera_id": CAMERA_ID,
                    "bbox": bbox,
                    "confidence": round(min(dwell_seconds / DWELL_TIME_THRESHOLD_SEC, 1.0), 2),
                    "extra": {
                        "dwell_time_sec": round(dwell_seconds, 1),
                        "posture_ratio": round(posture_ratio, 2),
                        "suspicious_posture": is_suspicious_posture,
                        "carrying_dangerous_object": dangerous_object is not None,
                        "dangerous_object_type": dangerous_object,  # e.g. "knife", or None
                    },
                }
                write_event(event, OUTPUT_JSON)
                print(f"[ALERT] Loitering/suspicious activity detected -> {event}")
                already_alerted = True  # don't fire again until they move away and come back

    print(f"\nDone. Any alerts were saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_video.mp4>")
        sys.exit(1)

    process_video(sys.argv[1])

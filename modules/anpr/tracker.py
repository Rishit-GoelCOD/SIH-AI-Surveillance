"""Simple IoU-based tracker for stabilizing plate readings across video frames."""

import time
from collections import Counter

import cv2

from .detector import PlateReader


def iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


class PlateTrack:
    def __init__(self, track_id, box, reading, det_conf, frame_idx):
        self.id = track_id
        self.box = box
        self.readings = [reading] if reading != "NOT READ" else []
        self.det_confidences = [det_conf]
        self.first_frame = frame_idx
        self.last_frame = frame_idx
        self.missed = 0

    def update(self, box, reading, det_conf, frame_idx):
        self.box = box
        if reading != "NOT READ":
            self.readings.append(reading)
        self.det_confidences.append(det_conf)
        self.last_frame = frame_idx
        self.missed = 0

    def final_number(self):
        if not self.readings:
            return "NOT READ"
        return Counter(self.readings).most_common(1)[0][0]

    def avg_confidence(self):
        return sum(self.det_confidences) / len(self.det_confidences)


def process_video(
    reader: PlateReader,
    video_path: str,
    out_path: str = "anpr_output.mp4",
    detect_every: int = 3,
    iou_threshold: float = 0.3,
    max_missed: int = 15,
    conf_threshold: float = 0.25,
):
    """Run plate detection + OCR across a video, tracking plates between frames."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    active_tracks = []
    finished_tracks = []
    next_id = 1
    frame_idx = 0

    start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % detect_every == 0:
            detections = reader.read_plate(frame, conf_threshold=conf_threshold)

            matched_ids = set()
            for det in detections:
                best_track, best_iou = None, 0
                for tr in active_tracks:
                    score = iou(tr.box, det["box"])
                    if score > best_iou:
                        best_track, best_iou = tr, score

                if best_track is not None and best_iou >= iou_threshold:
                    best_track.update(det["box"], det["number"], det["detection_confidence"], frame_idx)
                    matched_ids.add(best_track.id)
                else:
                    tr = PlateTrack(next_id, det["box"], det["number"], det["detection_confidence"], frame_idx)
                    active_tracks.append(tr)
                    matched_ids.add(next_id)
                    next_id += 1

            for tr in active_tracks:
                if tr.id not in matched_ids:
                    tr.missed += detect_every

            still_active = []
            for tr in active_tracks:
                if tr.missed > max_missed:
                    finished_tracks.append(tr)
                else:
                    still_active.append(tr)
            active_tracks = still_active

        # draw current active tracks on every frame
        for tr in active_tracks:
            x1, y1, x2, y2 = tr.box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = tr.final_number()
            cv2.putText(frame, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    finished_tracks.extend(active_tracks)

    print(f"Processed {frame_idx} frames in {time.time() - start:.1f}s")
    print(f"Output video saved to: {out_path}")

    return finished_tracks

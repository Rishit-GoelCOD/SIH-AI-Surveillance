import argparse
import json
import os
from datetime import datetime

import cv2

from tracker import ObjectTracker
from fence import VirtualFence
from events import EventWriter
from pathlib import Path
import sys

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from behavior.loitering import LoiteringDetector
from behavior.crowding import CrowdingDetector

def bbox_iou(box1, box2):
    """Calculate IoU between two [x1, y1, x2, y2] boxes."""

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
        intersection_width * intersection_height
    )

    area1 = (
        max(0, box1[2] - box1[0])
        * max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0])
        * max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def load_config(config_path):

    with open(config_path, "r") as file:
        return json.load(file)


def main():

    parser = argparse.ArgumentParser(
        description="SIH Detection and Tracking Pipeline"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Path to input video"
    )

    parser.add_argument(
        "--config",
        default="modules/detection_tracking/config.json",
        help="Path to configuration file"
    )

    args = parser.parse_args()

    # --------------------------------
    # Load configuration
    # --------------------------------

    config = load_config(args.config)

    model_path = config["model"]
    device = config["device"]
    confidence = config["confidence"]
    classes = config["classes"]
    camera_id = config["camera_id"]

    fence_config = config["fence"]

    point1 = tuple(fence_config["point1"])
    point2 = tuple(fence_config["point2"])

    # --------------------------------
    # Create output directory
    # --------------------------------

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = os.path.join(
        "output",
        timestamp
    )

    os.makedirs(output_dir, exist_ok=True)

    # Evidence snapshots
    evidence_dir = os.path.join(
    output_dir,
    "evidence"
    )
    
    os.makedirs(evidence_dir, exist_ok=True)
    
    evidence_count = 0

    events_path = os.path.join(
        output_dir,
        "events.jsonl"
    )

    video_path = os.path.join(
        output_dir,
        "annotated.mp4"
    )

    # --------------------------------
    # Open input video
    # --------------------------------

    cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {args.source}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    cap.release()

    if fps <= 0:
        fps = 30

    # --------------------------------
    # Video writer
    # --------------------------------

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    video_writer = cv2.VideoWriter(
        video_path,
        fourcc,
        fps,
        (width, height)
    )

    # --------------------------------
    # Create components
    # --------------------------------

    tracker = ObjectTracker(
        model_path=model_path,
        device=device,
        confidence=confidence,
        classes=classes
    )

    fence = VirtualFence(
        point1=point1,
        point2=point2,
    )

    event_writer = EventWriter(
        output_path=events_path
    )
    loitering_detector = LoiteringDetector(
    fps=fps,
    loiter_time_seconds=10,
    movement_threshold=120,
    cooldown_seconds=30
)
    crowding_detector = CrowdingDetector(
    crowd_threshold=20,
    required_frames=30,
    cooldown_seconds=30,
    fps=fps
)

    # --------------------------------
    # Process video
    # --------------------------------

    frame_number = 0
    crossing_count = 0
    loitering_count = 0
    crowding_count = 0

    # Prevent duplicate crossing events
    # caused by tracker ID switches
    recent_crossings = []

    DUPLICATE_FRAME_WINDOW = 15
    DUPLICATE_IOU_THRESHOLD = 0.5

    MIN_EVENT_CONFIDENCE = 0.30

    print("\nStarting Detection + Tracking")
    print("--------------------------------")
    print(f"Video: {args.source}")
    print(f"Camera: {camera_id}")
    print(f"Device: {device}")
    print(f"Confidence: {confidence}")
    print(f"Output: {output_dir}")
    print("--------------------------------\n")

    for frame, tracked_objects in tracker.track_video(
        args.source
    ):

        frame_number += 1

        # --------------------------------
        # Draw virtual fence
        # --------------------------------

        cv2.line(
            frame,
            point1,
            point2,
            (0, 255, 0),
            4
        )

        cv2.putText(
            frame,
            "VIRTUAL FENCE",
            (
                point1[0],
                point1[1] - 15
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # --------------------------------
        # Process tracked objects
        # --------------------------------

        for obj in tracked_objects:

            track_id = obj["track_id"]
            centroid = obj["centroid"]
            
                        # --------------------------------
            # Loitering detection
            # --------------------------------

            loiter_event = loitering_detector.update(
                track_id,
                centroid,
                frame_number
            )

            if loiter_event is not None:

                loitering_count += 1

                event = event_writer.write_event(
                    event_type="loitering",
                    camera_id=camera_id,
                    bbox=obj["bbox"],
                    confidence=obj["confidence"],
                    extra={
                        "track_id": track_id,
                        "class": obj["class_name"],
                        "duration_seconds": loiter_event["duration"],
                        "movement_pixels": loiter_event["movement"],
                        "frame": frame_number
                    }
                )

                cv2.putText(
                    frame,
                    "LOITERING DETECTED!",
                    (50, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (0, 165, 255),
                    3
                )

                print("\nLOITERING DETECTED")
                print(json.dumps(event, indent=2))
            # --------------------------------
            # Draw centroid
            # --------------------------------

            cx = int(centroid[0])
            cy = int(centroid[1])

            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

            # --------------------------------
            # Track ID
            # --------------------------------

            x1 = int(obj["bbox"][0])
            y1 = int(obj["bbox"][1])

            label = (
                f"ID {track_id} "
                f"{obj['class_name']} "
                f"{obj['confidence']:.2f}"
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            # --------------------------------
            # Fence crossing
            # --------------------------------

            direction = fence.check_crossing(
                track_id,
                centroid,
                frame_number
            )

            if direction is None:
                continue

            # --------------------------------
            # Ignore very weak detections
            # --------------------------------

            if obj["confidence"] < MIN_EVENT_CONFIDENCE:
                continue

            # --------------------------------
            # Duplicate crossing protection
            # --------------------------------

            current_bbox = obj["bbox"]
            is_duplicate = False

            for previous in recent_crossings:

                frames_apart = (
                    frame_number - previous["frame"]
                )

                if frames_apart < 0:
                    continue

                if frames_apart > DUPLICATE_FRAME_WINDOW:
                    continue

                iou = bbox_iou(
                    current_bbox,
                    previous["bbox"]
                )

                if iou >= DUPLICATE_IOU_THRESHOLD:
                    is_duplicate = True
                    break

            if is_duplicate:
                print(
                    f"Duplicate crossing ignored: "
                    f"track_id={track_id}, "
                    f"frame={frame_number}"
                )
                continue

            # --------------------------------
            # Store crossing
            # --------------------------------

            recent_crossings.append({
                "frame": frame_number,
                "bbox": current_bbox,
                "track_id": track_id,
                "direction": direction
            })

            # Remove old crossing records
            recent_crossings = [
                previous
                for previous in recent_crossings
                if (
                    frame_number - previous["frame"]
                    <= DUPLICATE_FRAME_WINDOW
                )
            ]

            # --------------------------------
            # Confirmed crossing
            # --------------------------------

            crossing_count += 1

            evidence_count += 1
            
            evidence_path = os.path.join(
            evidence_dir,
            f"event_{evidence_count:04d}_frame_{frame_number}.jpg"
            )
            
            cv2.imwrite(
            evidence_path,
            frame
            )
            
            print(f"Evidence saved: {evidence_path}")
            event = event_writer.write_event(
                event_type="fence_cross",
                camera_id=camera_id,
                bbox=obj["bbox"],
                confidence=obj["confidence"],
                extra={
                    "track_id": track_id,
                    "class": obj["class_name"],
                    "direction": direction,
                    "frame": frame_number
                }
            )

            # --------------------------------
            # Display event on video
            # --------------------------------

            cv2.putText(
                frame,
                "FENCE CROSSING!",
                (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 255),
                3
            )

            print("\nCONFIRMED FENCE CROSSING")
            print(json.dumps(event, indent=2))

        # --------------------------------
        # Crowding detection
        # --------------------------------

        crowd_event = crowding_detector.update(
            tracked_objects,
            frame_number
        )

        if crowd_event is not None:

            crowding_count += 1

            event = event_writer.write_event(
                event_type="crowding",
                camera_id=camera_id,
                bbox=[],
                confidence=1.0,
                extra={
                    "person_count": crowd_event["person_count"],
                    "threshold": crowd_event["threshold"],
                    "duration_frames": crowd_event["duration_frames"],
                    "frame": frame_number
                }
            )

            cv2.putText(
                frame,
                "CROWDING DETECTED!",
                (50, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3
            )

            print("\nCROWDING DETECTED")
            print(json.dumps(event, indent=2))

        # --------------------------------
        # Save frame
        # --------------------------------
                # --------------------------------
        # Cleanup inactive loitering tracks
        # --------------------------------

        active_track_ids = [
            obj["track_id"]
            for obj in tracked_objects
        ]

        loitering_detector.cleanup(
            active_track_ids
        )
        video_writer.write(frame)

    # --------------------------------
    # Cleanup
    # --------------------------------

    video_writer.release()

    print("\n================================")
    print("PIPELINE COMPLETE")
    print("================================")
    print(f"Frames processed: {frame_number}")
    print(f"Fence crossings: {crossing_count}")
    print(f"Loitering alerts: {loitering_count}")
    print(f"Crowding alerts: {crowding_count}")
    print(f"Annotated video: {video_path}")
    print(f"Events: {events_path}")


if __name__ == "__main__":
    main()

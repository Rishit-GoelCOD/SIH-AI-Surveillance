import argparse
import json
import os
from datetime import datetime

import cv2

from tracker import ObjectTracker
from fence import VirtualFence
from events import EventWriter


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
        cooldown_frames=30
    )

    event_writer = EventWriter(
        output_path=events_path
    )

    # --------------------------------
    # Process video
    # --------------------------------

    frame_number = 0
    crossing_count = 0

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

            # Draw centroid
            cx = int(centroid[0])
            cy = int(centroid[1])

            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

            # Track ID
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

            crossing_count += 1

            # Create event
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

            print("\nFENCE CROSSING")
            print(json.dumps(event, indent=2))

        # --------------------------------
        # Save frame
        # --------------------------------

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
    print(f"Annotated video: {video_path}")
    print(f"Events: {events_path}")


if __name__ == "__main__":
    main()
"""
tamper_detect/main.py  — standalone runner for camera tamper detection.

Usage:
    python main.py --source path/to/video.mp4
    python main.py --source 0                   # webcam
    python main.py --source data/dark.mp4 --headless   # no display window
"""
import argparse
import json
import sys
import os

import cv2

# Fix: import from the file in the same directory (was broken as 'from src.tamper_detector')
from tamper_detector import TamperDetector


def main():
    parser = argparse.ArgumentParser(description="Camera Tamper Detection")
    parser.add_argument(
        "--source",
        required=True,
        help="Video file path, RTSP URL, or webcam index (e.g. 0)"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable cv2.imshow (use on servers / Docker)"
    )
    args = parser.parse_args()

    # Accept webcam index as int
    source = args.source
    try:
        source = int(source)
    except ValueError:
        pass

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open source: {source}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30

    delay = int(1000 / fps)
    detector = TamperDetector(fps)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.check_frame(frame)

        # Terminal output
        print(
            "Brightness:", round(result["brightness"], 2),
            "Variance:", round(result["variance"], 2),
            "Difference:", round(result["difference"], 2),
            "Status:", result["status"]
        )

        # Print JSON event only when tamper is detected
        if result["event"] is not None:
            print("\n===== TAMPER EVENT =====")
            print(json.dumps(result["event"], indent=4))
            print("========================\n")

        # Display (disabled in headless mode)
        if not args.headless:
            cv2.putText(
                frame,
                f"Brightness: {result['brightness']:.2f}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            cv2.putText(
                frame,
                f"Variance: {result['variance']:.2f}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            cv2.putText(
                frame,
                f"Difference: {result['difference']:.2f}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            cv2.putText(
                frame,
                result["status"],
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )
            cv2.imshow("Camera Tamper Detection", frame)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
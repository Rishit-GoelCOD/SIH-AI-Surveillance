"""
Command-line entry point for the ANPR pipeline.

Usage:
    # Run on a single image
    python -m src.main --weights weights/best.pt --image path/to/car.jpg

    # Run on a video (with tracking across frames)
    python -m src.main --weights weights/best.pt --video path/to/clip.mp4 --out anpr_output.mp4
"""

import argparse
import os

import cv2
import matplotlib.pyplot as plt

from .detector import PlateReader
from .plate_format import plate_quality_label
from .tracker import process_video


def show_image_results(image, results, title="ANPR Result", save_path=None):
    annotated = image.copy()
    for r in results:
        x1, y1, x2, y2 = r["box"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
        label = r["number"]
        cv2.putText(annotated, label, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    if save_path:
        plt.savefig(save_path)
    plt.show()

    return annotated


def run_on_image(reader: PlateReader, image_path: str, out_path: str):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    results = reader.read_plate(image)

    print("=" * 50)
    print("           ANPR RESULT")
    print("=" * 50)

    if not results:
        print("No license plate detected.")
        return

    for i, r in enumerate(results, 1):
        quality = plate_quality_label(r["number"])
        print(f"Plate {i}: {r['number']}  (confidence: {r['detection_confidence']}, {quality})")

    annotated = show_image_results(image, results, save_path=out_path)
    cv2.imwrite(out_path, annotated)
    print(f"\nAnnotated image saved to {out_path}")


def run_on_video(reader: PlateReader, video_path: str, out_path: str):
    tracks = process_video(reader, video_path, out_path=out_path)
    valid_tracks = [t for t in tracks if t.final_number() != "NOT READ"]

    print("\n" + "=" * 60)
    print(f"{'Plate Number':<15}{'Avg Det Conf':<15}{'First Frame':<13}{'Last Frame':<12}{'Frames'}")
    print("=" * 60)
    for t in valid_tracks:
        print(
            f"{t.final_number():<15}{t.avg_confidence():<15.2f}"
            f"{t.first_frame:<13}{t.last_frame:<12}{len(t.det_confidences)}"
        )

    print(f"\nUnique plates detected: {len(valid_tracks)}")


def main():
    parser = argparse.ArgumentParser(description="Automatic Number Plate Recognition (ANPR)")
    parser.add_argument("--weights", required=True, help="Path to trained YOLO weights (e.g. weights/best.pt)")
    parser.add_argument("--device", default=0, help="0 for first GPU, or 'cpu'")
    parser.add_argument("--image", help="Path to a single image to run ANPR on")
    parser.add_argument("--video", help="Path to a video to run ANPR + tracking on")
    parser.add_argument("--out", default=None, help="Output path for annotated image/video")
    args = parser.parse_args()

    if not args.image and not args.video:
        parser.error("Provide either --image or --video")

    device = "cpu" if str(args.device).lower() == "cpu" else int(args.device)
    reader = PlateReader(args.weights, device=device)

    if args.image:
        out_path = args.out or "annotated_output.jpg"
        run_on_image(reader, args.image, out_path)

    if args.video:
        out_path = args.out or "anpr_output.mp4"
        run_on_video(reader, args.video, out_path)


if __name__ == "__main__":
    main()

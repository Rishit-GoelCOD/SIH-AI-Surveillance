import cv2
import os


VIDEO_PATH = "data/raw_footage/test_video.mp4"
OUTPUT_DIR = "data/dataset/images"

FRAME_INTERVAL = 15


os.makedirs(OUTPUT_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open video.")


frame_number = 0
saved = 0


while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_number % FRAME_INTERVAL == 0:

        filename = os.path.join(
            OUTPUT_DIR,
            f"frame_{frame_number:06d}.jpg"
        )

        cv2.imwrite(filename, frame)

        saved += 1

    frame_number += 1


cap.release()


print("--------------------------------")
print("Frame extraction complete")
print("--------------------------------")
print(f"Frames processed: {frame_number}")
print(f"Frames saved: {saved}")
print(f"Output directory: {OUTPUT_DIR}")
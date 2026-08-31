import cv2

from ultralytics import YOLO


VIDEO_PATH = "data/raw_footage/test_video.mp4"
OUTPUT_PATH = "tracking_fence_test.mp4"

MODEL_PATH = "yolov8n.pt"

# Temporary fence
LINE_START = (200, 570)
LINE_END = (1800, 570)

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        tracker="bytetrack.yaml",
        classes=[0, 2, 3, 5, 7],
        device="mps",
        persist=True,
        verbose=False
    )

    result = results[0]

    # Draw virtual fence
    cv2.line(
        frame,
        LINE_START,
        LINE_END,
        (0, 255, 0),
        4
    )

    cv2.putText(
        frame,
        "VIRTUAL FENCE",
        (LINE_START[0], LINE_START[1] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().tolist()
        ids = result.boxes.id.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()

        for bbox, track_id, class_id in zip(
            boxes,
            ids,
            classes
        ):

            x1, y1, x2, y2 = map(int, bbox)

            # Bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

            # Centroid
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

            # Track ID
            label = f"ID {track_id}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

    out.write(frame)

cap.release()
out.release()

print(f"Saved: {OUTPUT_PATH}")
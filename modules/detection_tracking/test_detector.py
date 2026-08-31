import cv2

from detector import ObjectDetector


VIDEO_PATH = "data/raw_footage/test_video.mp4"


detector = ObjectDetector()

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")


# Get total number of frames
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Jump to the middle of the video
middle_frame = total_frames // 2
cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)

ret, frame = cap.read()

if not ret:
    raise RuntimeError("Could not read the middle frame.")


detections = detector.detect(frame)

print("\nDetections:")
print("-" * 50)

for detection in detections:
    print(detection)

print("-" * 50)
print(f"Total detections: {len(detections)}")

cap.release()
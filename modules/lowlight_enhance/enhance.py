import cv2
import numpy as np
import json
import uuid
from datetime import datetime, timezone


def enhance_frame(frame):
    """Full enhancement pipeline: adaptive gamma + CLAHE + sharpening + saturation boost + noise cleanup."""

    # Step 1: Adaptive gamma - stronger correction for darker frames, gentler for less-dark ones
    gray_check = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = gray_check.mean()
    # darker frame -> higher gamma (more brightening); dimmer-but-not-black -> lower gamma
    gamma = np.clip(2.2 - (mean_brightness / 100.0), 1.2, 2.5)
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                       for i in range(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(frame, table)

    # Step 2: CLAHE - local contrast improvement
    lab = cv2.cvtColor(gamma_corrected, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    enhanced_lab = cv2.merge((l_enhanced, a, b))
    enhanced_frame = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    # Step 3: Bilateral filter - smooth noise, keep edges
    enhanced_frame = cv2.bilateralFilter(enhanced_frame, d=5, sigmaColor=50, sigmaSpace=50)

    # Step 4: Sharpening - bring back crisp detail after smoothing
    sharpen_kernel = np.array([[0, -1, 0],
                                [-1, 5, -1],
                                [0, -1, 0]])
    enhanced_frame = cv2.filter2D(enhanced_frame, -1, sharpen_kernel)

    # Step 5: Saturation boost - fix washed-out colours from brightening
    hsv = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2HSV).astype("float32")
    h, s, v = cv2.split(hsv)
    s = np.clip(s * 1.25, 0, 255)
    hsv_boosted = cv2.merge([h, s, v]).astype("uint8")
    enhanced_frame = cv2.cvtColor(hsv_boosted, cv2.COLOR_HSV2BGR)

    return enhanced_frame

def is_low_light(frame, brightness_threshold=80):
    """Check if a frame is dark enough to count as 'low light'."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = gray.mean()
    return mean_brightness < brightness_threshold, mean_brightness


def make_event(camera_id, confidence, brightness_before, brightness_after):
    return {
        "event_type": "low_light",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "camera_id": camera_id,
        "bbox": [],
        "confidence": round(confidence, 2),
        "extra": {
            "event_id": f"evt_{uuid.uuid4().hex[:8]}",
            "brightness_before": round(float(brightness_before), 2),
            "brightness_after": round(float(brightness_after), 2)
        }
    }


def process_video(video_path, camera_id="cam_03", output_json="events.jsonl",
                   save_enhanced_video=None):
    cap = cv2.VideoCapture(video_path)

    writer = None
    if save_enhanced_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(save_enhanced_video, fourcc, fps, (width, height))

    events = []
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        dark, brightness_before = is_low_light(frame)
        enhanced = enhance_frame(frame) if dark else frame

        if dark:
            _, brightness_after = is_low_light(enhanced)
            confidence = min(1.0, (80 - brightness_before) / 80)
            event = make_event(camera_id, confidence, brightness_before, brightness_after)
            events.append(event)

        if writer:
            writer.write(enhanced)

    cap.release()
    if writer:
        writer.release()

    with open(output_json, "a") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")

    print(f"Processed {frame_count} frames. Logged {len(events)} low_light events.")
    return events


if __name__ == "__main__":
    process_video(
        video_path="../../data/raw_footage/night/sample.mp4",
        camera_id="cam_03",
        output_json="events.jsonl",
        save_enhanced_video="enhanced_output.mp4"
    )
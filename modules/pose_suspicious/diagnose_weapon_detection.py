"""
diagnose_weapon_detection.py
------------------------------
A throwaway diagnostic script -- NOT part of your final submission.
Just checks: does the weapon model see ANYTHING in this video at all?
Ignores confidence thresholds and person-overlap logic completely, so we
can tell whether the problem is "model can't see the gun" vs. "model sees
it but our overlap-with-person logic is filtering it out".
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["ORT_NUM_THREADS"] = "1"

import cv2
import sys
from ultralytics import YOLO

if len(sys.argv) < 2:
    print("Usage: python diagnose_weapon_detection.py <path_to_video.mp4>")
    sys.exit(1)

video_path = sys.argv[1]
model = YOLO("weapon_detector.onnx", task="detect")

cap = cv2.VideoCapture(video_path)
frame_number = 0
total_detections = 0
highest_confidence_seen = 0.0

print("Scanning every frame for ANY gun/knife detection, no filtering...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_number += 1

    results = model(frame, verbose=False)[0]

    for box in results.boxes:
        class_name = model.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        total_detections += 1
        highest_confidence_seen = max(highest_confidence_seen, confidence)
        print(f"Frame {frame_number}: saw '{class_name}' at confidence {confidence:.2f}")

cap.release()

print("\n--- SUMMARY ---")
print(f"Total frames scanned: {frame_number}")
print(f"Total raw detections (any confidence): {total_detections}")
print(f"Highest confidence seen: {highest_confidence_seen:.2f}")

if total_detections == 0:
    print("\nThe model saw NOTHING at all -- likely the gun in your video")
    print("doesn't visually match what this model was trained on (angle,")
    print("lighting, gun type, distance, video quality, etc.)")
elif highest_confidence_seen < 0.4:
    print("\nThe model DID detect something, but confidence stayed below")
    print("our 0.4 threshold -- we should lower OBJECT_CONFIDENCE_THRESHOLD.")
else:
    print("\nThe model detected it confidently -- the problem is likely in")
    print("the person-overlap check, not the detection itself.")

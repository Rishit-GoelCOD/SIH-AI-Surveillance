"""
shared_utils.py
----------------
Simple helper functions that EVERY module (all 6 people) should use.
Keeping this the same for everyone means all 6 outputs merge cleanly later.
"""

import cv2
import json
import datetime


def read_frames(video_path):
    """
    Opens a video file and gives you one frame (one image) at a time.
    Think of a video as a flipbook of thousands of photos ("frames").
    This function hands you those photos one by one, in order.
    """
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        yield frame
    cap.release()


def write_event(event_dict, output_path="events.json"):
    """
    Saves one "something happened" event as a line of JSON text in a file.
    Every module must save events in this exact shape, so all 6 modules'
    outputs can be read together later by one dashboard.
    """
    event_dict["timestamp"] = datetime.datetime.utcnow().isoformat()
    with open(output_path, "a") as f:
        f.write(json.dumps(event_dict) + "\n")

from tracker import ObjectTracker
from fence import VirtualFence


VIDEO_PATH = "data/raw_footage/test_video.mp4"

fence = VirtualFence(
    point1=(200, 570),
    point2=(1800, 570)
)

tracker = ObjectTracker()

frame_number = 0
crossings = 0

for tracked_objects in tracker.track_video(VIDEO_PATH):

    frame_number += 1

    for obj in tracked_objects:

        track_id = obj["track_id"]
        centroid = obj["centroid"]

        direction = fence.check_crossing(
            track_id,
            centroid
        )

        if direction is not None:

            crossings += 1

            print("\n🚨 FENCE CROSSING DETECTED")
            print(f"Frame: {frame_number}")
            print(f"Track ID: {track_id}")
            print(f"Class: {obj['class_name']}")
            print(f"Confidence: {obj['confidence']:.2f}")
            print(f"Centroid: {centroid}")
            print(f"Direction: {direction}")

    if frame_number >= 1000:
        break


print("\n" + "=" * 50)
print(f"Frames processed: {frame_number}")
print(f"Fence crossings detected: {crossings}")
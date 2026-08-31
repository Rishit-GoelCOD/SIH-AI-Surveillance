from tracker import ObjectTracker


VIDEO_PATH = "data/raw_footage/test_video.mp4"

tracker = ObjectTracker()

frame_number = 0

# Keep track of the last position of each ID
previous_positions = {}

for tracked_objects in tracker.track_video(VIDEO_PATH):

    frame_number += 1

    for obj in tracked_objects:

        track_id = obj["track_id"]
        centroid = obj["centroid"]

        if track_id in previous_positions:

            previous = previous_positions[track_id]

            dx = centroid[0] - previous[0]
            dy = centroid[1] - previous[1]

            # Print objects that are actually moving
            if abs(dx) > 2 or abs(dy) > 2:

                print(
                    f"Frame {frame_number} | "
                    f"ID={track_id} | "
                    f"Previous={previous} | "
                    f"Current={centroid} | "
                    f"Movement=({dx:.1f}, {dy:.1f})"
                )

        previous_positions[track_id] = centroid

    if frame_number >= 500:
        break

print("\nTrajectory test complete.")
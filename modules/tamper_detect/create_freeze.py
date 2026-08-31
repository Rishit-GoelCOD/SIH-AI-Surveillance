import cv2
import os

input_video = "data/test.mp4"
output_video = "data/freeze.mp4"

cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print("ERROR: test.mp4 open nahi ho rahi")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_video,
    fourcc,
    fps,
    (width, height)
)

frozen_frame = None
frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    video_time = frame_count / fps

    # 5 to 10 seconds freeze
    if 5 <= video_time <= 10:

        if frozen_frame is None:
            frozen_frame = frame.copy()

        frame = frozen_frame.copy()

    else:

        frozen_frame = None

    out.write(frame)

cap.release()
out.release()

if os.path.exists(output_video):
    print("SUCCESS!")
    print("freeze.mp4 created at:")
    print(os.path.abspath(output_video))
else:
    print("ERROR: freeze.mp4 create nahi hui")
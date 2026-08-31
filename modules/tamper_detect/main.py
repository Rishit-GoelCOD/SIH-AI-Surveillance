import cv2
import json

from src.tamper_detector import TamperDetector


cap = cv2.VideoCapture("data/dark.mp4")

if not cap.isOpened():
    print("ERROR: Video open nahi ho rahi")
    exit()


fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

delay = int(1000 / fps)

detector = TamperDetector(fps)


while True:

    ret, frame = cap.read()

    if not ret:
        break

    result = detector.check_frame(frame)

    # Terminal information
    print(
        "Brightness:", round(result["brightness"], 2),
        "Variance:", round(result["variance"], 2),
        "Difference:", round(result["difference"], 2),
        "Status:", result["status"]
    )

    # Print JSON event only when tamper is detected
    if result["event"] is not None:

        print("\n===== TAMPER EVENT =====")

        print(
            json.dumps(
                result["event"],
                indent=4
            )
        )

        print("========================\n")

    # Display
    cv2.putText(
        frame,
        f"Brightness: {result['brightness']:.2f}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Variance: {result['variance']:.2f}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Difference: {result['difference']:.2f}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        result["status"],
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    cv2.imshow(
        "Camera Tamper Detection",
        frame
    )

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
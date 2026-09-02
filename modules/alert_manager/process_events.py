import argparse
import json
import os

import cv2


def load_events(events_path):
    events = []

    with open(events_path, "r") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON line")

    return events


def extract_frame(source, frame_number, output_path):
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Could not open video: {source}")
        return False

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    ok, frame = cap.read()

    if ok:
        cv2.imwrite(output_path, frame)

    cap.release()

    return ok


def classify_alert(confidence):
    if confidence >= 0.70:
        return "HIGH"

    if confidence >= 0.40:
        return "MEDIUM"

    return "LOW"


def main():

    parser = argparse.ArgumentParser(
        description="SIH Security Event Processor"
    )

    parser.add_argument(
        "--events",
        required=True,
        help="Path to events.jsonl"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Path to original video"
    )

    parser.add_argument(
        "--output",
        default="output/alert_system",
        help="Output directory"
    )

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    evidence_dir = os.path.join(
        args.output,
        "evidence"
    )

    os.makedirs(evidence_dir, exist_ok=True)

    events = load_events(args.events)

    alerts = []

    high_count = 0
    medium_count = 0
    low_count = 0

    print("\n================================")
    print("SECURITY EVENT PROCESSOR")
    print("================================")

    print(f"Events input: {args.events}")
    print(f"Video input: {args.source}")
    print(f"Total events: {len(events)}")
    print()

    for index, event in enumerate(events, start=1):

        confidence = float(
            event.get("confidence", 0.0)
        )

        frame_number = event.get(
            "extra", {}
        ).get(
            "frame",
            0
        )

        track_id = event.get(
            "extra", {}
        ).get(
            "track_id"
        )

        direction = event.get(
            "extra", {}
        ).get(
            "direction",
            "unknown"
        )

        alert_level = classify_alert(
            confidence
        )

        evidence_filename = (
            f"event_{index:04d}_"
            f"frame_{frame_number}.jpg"
        )

        evidence_path = os.path.join(
            evidence_dir,
            evidence_filename
        )

        extracted = extract_frame(
            args.source,
            frame_number,
            evidence_path
        )

        alert = {
            "alert_id": f"ALERT-{index:04d}",
            "event_type": event.get(
                "event_type"
            ),
            "alert_level": alert_level,
            "timestamp": event.get(
                "timestamp"
            ),
            "camera_id": event.get(
                "camera_id"
            ),
            "confidence": confidence,
            "track_id": track_id,
            "direction": direction,
            "frame": frame_number,
            "bbox": event.get(
                "bbox"
            ),
            "evidence": (
                evidence_path
                if extracted
                else None
            )
        }

        alerts.append(alert)

        if alert_level == "HIGH":
            high_count += 1

        elif alert_level == "MEDIUM":
            medium_count += 1

        else:
            low_count += 1

        print(
            f"[{alert_level}] "
            f"Alert {index}: "
            f"track={track_id}, "
            f"frame={frame_number}, "
            f"confidence={confidence:.2f}"
        )

    alerts_path = os.path.join(
        args.output,
        "alerts.json"
    )

    with open(alerts_path, "w") as file:
        json.dump(
            alerts,
            file,
            indent=2
        )

    summary = {
        "total_alerts": len(alerts),
        "high": high_count,
        "medium": medium_count,
        "low": low_count,
        "source_events": args.events,
        "source_video": args.source
    }

    summary_path = os.path.join(
        args.output,
        "summary.json"
    )

    with open(summary_path, "w") as file:
        json.dump(
            summary,
            file,
            indent=2
        )

    print()
    print("================================")
    print("ALERT PROCESSING COMPLETE")
    print("================================")

    print(f"Total alerts: {len(alerts)}")
    print(f"HIGH: {high_count}")
    print(f"MEDIUM: {medium_count}")
    print(f"LOW: {low_count}")

    print()
    print(f"Alerts: {alerts_path}")
    print(f"Summary: {summary_path}")
    print(f"Evidence: {evidence_dir}")


if __name__ == "__main__":
    main()
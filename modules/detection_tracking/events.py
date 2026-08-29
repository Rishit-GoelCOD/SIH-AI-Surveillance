import json
from datetime import datetime, timezone


class EventWriter:

    def __init__(self, output_path="events.jsonl"):
        self.output_path = output_path

    def write_event(
        self,
        event_type,
        camera_id,
        bbox,
        confidence,
        extra=None
    ):

        event = {
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "camera_id": camera_id,
            "bbox": bbox,
            "confidence": confidence,
            "extra": extra or {}
        }

        with open(self.output_path, "a") as file:
            file.write(
                json.dumps(event) + "\n"
            )

        return event
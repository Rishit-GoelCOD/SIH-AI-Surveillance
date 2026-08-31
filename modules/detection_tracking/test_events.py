from events import EventWriter


writer = EventWriter(
    "test_events.jsonl"
)


event = writer.write_event(
    event_type="fence_cross",
    camera_id="cam_01",
    bbox=[500, 400, 600, 600],
    confidence=0.82,
    extra={
        "track_id": 158,
        "class": "person",
        "direction": "side_a_to_side_b"
    }
)


print("Event created:")
print(event)
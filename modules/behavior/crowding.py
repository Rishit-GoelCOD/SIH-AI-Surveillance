class CrowdingDetector:
    """
    Detects unusually high numbers of people in a scene.

    A crowding alert is generated when the number of
    simultaneously tracked people reaches the configured
    threshold for a sustained number of frames.
    """

    def __init__(
        self,
        crowd_threshold=20,
        required_frames=30,
        cooldown_seconds=30,
        fps=30
    ):
        self.crowd_threshold = crowd_threshold
        self.required_frames = required_frames

        self.cooldown_frames = int(
            cooldown_seconds * fps
        )

        self.above_threshold_frames = 0
        self.last_alert_frame = -999999

    def update(self, tracked_objects, frame_number):
        """
        Returns a crowding event dictionary when crowding
        is confirmed, otherwise returns None.
        """

        person_count = sum(
            1
            for obj in tracked_objects
            if obj.get("class_name") == "person"
        )

        if person_count < self.crowd_threshold:
            self.above_threshold_frames = 0
            return None

        self.above_threshold_frames += 1

        if self.above_threshold_frames < self.required_frames:
            return None

        if (
            frame_number - self.last_alert_frame
            < self.cooldown_frames
        ):
            return None

        self.last_alert_frame = frame_number

        return {
            "person_count": person_count,
            "threshold": self.crowd_threshold,
            "duration_frames": self.above_threshold_frames
        }
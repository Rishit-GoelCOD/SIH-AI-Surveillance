import math


class LoiteringDetector:
    """
    Detects people who remain within approximately the same area
    for longer than a configured duration.
    """

    def __init__(
        self,
        fps=30,
        loiter_time_seconds=15,
        movement_threshold=80,
        cooldown_seconds=30
    ):
        self.fps = fps
        self.loiter_frames = int(
            loiter_time_seconds * fps
        )

        self.movement_threshold = movement_threshold
        self.cooldown_frames = int(
            cooldown_seconds * fps
        )

        # track_id -> tracking information
        self.tracks = {}

    def _distance(self, p1, p2):
        return math.sqrt(
            (p1[0] - p2[0]) ** 2
            + (p1[1] - p2[1]) ** 2
        )

    def update(self, track_id, centroid, frame_number):
        """
        Update a tracked person's position.

        Returns:
            dict when loitering is confirmed
            None otherwise
        """

        if track_id not in self.tracks:

            self.tracks[track_id] = {
                "start_centroid": centroid,
                "last_centroid": centroid,
                "start_frame": frame_number,
                "last_frame": frame_number,
                "alerted": False,
                "last_alert_frame": -999999
            }

            return None

        data = self.tracks[track_id]

        data["last_centroid"] = centroid
        data["last_frame"] = frame_number

        # Distance from where this person originally started
        total_distance = self._distance(
            data["start_centroid"],
            centroid
        )

        # Person has moved too far; reset the loitering timer
        if total_distance > self.movement_threshold:

            data["start_centroid"] = centroid
            data["start_frame"] = frame_number
            data["alerted"] = False

            return None

        duration_frames = (
            frame_number - data["start_frame"]
        )

        if duration_frames < self.loiter_frames:
            return None

        # Avoid repeatedly generating alerts
        if (
            frame_number - data["last_alert_frame"]
            < self.cooldown_frames
        ):
            return None

        data["last_alert_frame"] = frame_number
        data["alerted"] = True

        duration_seconds = duration_frames / self.fps

        return {
            "track_id": track_id,
            "duration": round(duration_seconds, 2),
            "movement": round(total_distance, 2),
            "centroid": centroid
        }

    def cleanup(self, active_track_ids):
        """
        Remove tracks that are no longer active.
        """

        active_track_ids = set(active_track_ids)

        stale_tracks = [
            track_id
            for track_id in self.tracks
            if track_id not in active_track_ids
        ]

        for track_id in stale_tracks:
            del self.tracks[track_id]

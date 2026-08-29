class VirtualFence:
    def __init__(self, point1, point2, cooldown_frames=30):
        self.point1 = point1
        self.point2 = point2
        self.cooldown_frames = cooldown_frames

        self.previous_sides = {}
        self.last_crossing_frame = {}

    def _side_of_line(self, point):
        x, y = point

        x1, y1 = self.point1
        x2, y2 = self.point2

        value = (
            (x2 - x1) * (y - y1)
            - (y2 - y1) * (x - x1)
        )

        if value > 0:
            return 1

        if value < 0:
            return -1

        return 0

    def check_crossing(self, track_id, centroid, frame_number):

        current_side = self._side_of_line(centroid)

        if track_id not in self.previous_sides:
            self.previous_sides[track_id] = current_side
            return None

        previous_side = self.previous_sides[track_id]

        self.previous_sides[track_id] = current_side

        if current_side == 0:
            return None

        if previous_side == 0:
            return None

        # Prevent rapid repeated crossings
        if track_id in self.last_crossing_frame:

            frames_since_crossing = (
                frame_number -
                self.last_crossing_frame[track_id]
            )

            if frames_since_crossing < self.cooldown_frames:
                return None

        if previous_side != current_side:

            if previous_side == -1 and current_side == 1:
                self.last_crossing_frame[track_id] = frame_number
                return "side_a_to_side_b"

            if previous_side == 1 and current_side == -1:
                self.last_crossing_frame[track_id] = frame_number
                return "side_b_to_side_a"

        return None
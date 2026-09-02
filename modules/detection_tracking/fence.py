class VirtualFence:

    def __init__(self, point1, point2):
        self.point1 = point1
        self.point2 = point2

        # Last known side for each tracked person
        self.previous_sides = {}

        # Tracks that have already generated a crossing event
        self.crossed_tracks = set()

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

        # Already generated an event for this person
        if track_id in self.crossed_tracks:
            return None

        current_side = self._side_of_line(centroid)

        # First observation of this track
        if track_id not in self.previous_sides:
            if current_side != 0:
                self.previous_sides[track_id] = current_side
            return None

        previous_side = self.previous_sides[track_id]

        # Don't update state while exactly on the fence
        if current_side == 0:
            return None

        self.previous_sides[track_id] = current_side

        if previous_side == 0:
            return None

        if previous_side == current_side:
            return None

        # A genuine side change = crossing
        direction = None

        if previous_side == -1 and current_side == 1:
            direction = "side_a_to_side_b"

        elif previous_side == 1 and current_side == -1:
            direction = "side_b_to_side_a"

        if direction is not None:
            self.crossed_tracks.add(track_id)
            return direction

        return None

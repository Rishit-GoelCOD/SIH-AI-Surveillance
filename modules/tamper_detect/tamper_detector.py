import cv2
import config
from datetime import datetime


class TamperDetector:

    def __init__(self, fps=30):

        self.camera_id = config.CAMERA_ID

        self.blackout_brightness = config.BLACKOUT_BRIGHTNESS
        self.blackout_variance = config.BLACKOUT_VARIANCE

        self.freeze_threshold = config.FREEZE_THRESHOLD
        self.freeze_frames = int(
            fps * config.FREEZE_DURATION
        )

        self.previous_frame = None

        self.freeze_count = 0

        self.tamper_active = False

        self.recovery_count = 0

    def check_frame(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        brightness = gray.mean()
        variance = gray.var()

        difference_score = 0

        tamper_type = None
        confidence = 0.0

        # --------------------------------
        # BLACKOUT CHECK
        # --------------------------------

        blackout = (
            brightness < self.blackout_brightness
            and variance < self.blackout_variance
        )

        # --------------------------------
        # FREEZE CHECK
        # --------------------------------

        freeze = False

        if self.previous_frame is not None:

            difference = cv2.absdiff(
                self.previous_frame,
                gray
            )

            difference_score = difference.mean()

            if difference_score < self.freeze_threshold:

                self.freeze_count += 1

            else:

                self.freeze_count = 0

        self.previous_frame = gray.copy()

        if self.freeze_count >= self.freeze_frames:

            freeze = True

        # --------------------------------
        # DETERMINE TAMPER
        # --------------------------------

        if blackout:

            tamper_type = "blackout"

            # Lower brightness = stronger blackout
            brightness_score = max(
                0,
                1 - (
                    brightness /
                    self.blackout_brightness
                )
            )

            # Lower variance = stronger blackout
            variance_score = max(
                0,
                1 - (
                    variance /
                    self.blackout_variance
                )
            )

            confidence = (
                brightness_score +
                variance_score
            ) / 2

        elif freeze:

            tamper_type = "freeze"

            # Lower difference = stronger freeze
            confidence = max(
                0,
                1 - (
                    difference_score /
                    self.freeze_threshold
                )
            )

        # Keep confidence between 0 and 1
        confidence = min(
            1.0,
            max(0.0, confidence)
        )

        # --------------------------------
        # STATUS
        # --------------------------------

        if tamper_type is not None:

            status = (
                "CAMERA TAMPERED - "
                + tamper_type.upper()
            )

        else:

            status = "CAMERA NORMAL"

        # --------------------------------
        # EVENT CONTROL
        # --------------------------------

        event = None

        if tamper_type is not None:

            self.recovery_count = 0

            # Only first detection creates event
            if not self.tamper_active:

                event = {
                    "event_type": "tamper",
                    "timestamp": datetime.now().astimezone().isoformat(),
                    "camera_id": self.camera_id,
                    "bbox": [],
                    "confidence": round(confidence, 2),
                    "extra": {
                        "tamper_type": tamper_type,
                        "brightness": round(float(brightness), 2),
                        "variance": round(float(variance), 2),
                        "frame_difference": round(
                            float(difference_score),
                            2
                        )
                    }
                }

                self.tamper_active = True

        # --------------------------------
        # RECOVERY
        # --------------------------------

        else:

            if self.tamper_active:

                self.recovery_count += 1

                if (
                    self.recovery_count
                    >= config.RECOVERY_FRAMES
                ):

                    status = "CAMERA RECOVERED"

                    event = {
                        "type": "recovery"
                    }

                    self.tamper_active = False

                    self.recovery_count = 0

        return {

            "status": status,

            "brightness": brightness,

            "variance": variance,

            "difference": difference_score,

            "confidence": confidence,

            "event": event
        }
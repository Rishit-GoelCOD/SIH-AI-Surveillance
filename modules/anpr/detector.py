"""
License plate detection + OCR.

Loads a YOLO plate-detector model and runs Tesseract OCR on each detected
plate crop, trying a few preprocessing variants and PSM modes to squeeze
out the most reliable reading.
"""

import re
from collections import Counter

import cv2
import pytesseract
from ultralytics import YOLO


def clean_plate(text: str, min_len: int = 6, max_len: int = 12) -> str:
    """Uppercase, strip non-alphanumerics, and reject obviously-bad lengths."""
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    if not (min_len <= len(text) <= max_len):
        return ""
    return text


class PlateReader:
    """Wraps a YOLO plate detector + Tesseract OCR pipeline."""

    def __init__(self, model_path: str, device: int | str = 0):
        """
        model_path: path to a trained YOLO weights file (e.g. best.pt)
        device: 0 for first GPU, or "cpu" if no GPU is available
        """
        self.model = YOLO(model_path)
        self.device = device

    def read_plate(self, image, conf_threshold: float = 0.25):
        """
        image: either a file path (str) or an already-loaded BGR numpy array.
        Returns a list of dicts: number, detection_confidence, box, crop.
        """
        if isinstance(image, str):
            image = cv2.imread(image)

        h, w = image.shape[:2]

        prediction = self.model.predict(
            source=image,
            conf=conf_threshold,
            device=self.device,
            verbose=False,
        )[0]

        detected_plates = []

        for box in prediction.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # small margin around the box
            x1, y1 = max(0, x1 - 5), max(0, y1 - 5)
            x2, y2 = min(w, x2 + 5), min(h, y2 + 5)

            plate = image[y1:y2, x1:x2]
            if plate.size == 0:
                continue

            plate_big = cv2.resize(plate, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(plate_big, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 9, 75, 75)
            sharp = cv2.addWeighted(gray, 1.5, cv2.GaussianBlur(gray, (0, 0), 3), -0.5, 0)
            _, otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            candidates = []
            for img in (gray, sharp, otsu):
                for psm in (6, 7, 8, 13):
                    text = pytesseract.image_to_string(
                        img,
                        config=f"--psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                    )
                    text = clean_plate(text)
                    if text:
                        candidates.append(text)

            best_text = Counter(candidates).most_common(1)[0][0] if candidates else "NOT READ"

            detected_plates.append(
                {
                    "number": best_text,
                    "detection_confidence": round(float(box.conf[0]), 3),
                    "box": (x1, y1, x2, y2),
                    "crop": plate_big,
                }
            )

        return detected_plates

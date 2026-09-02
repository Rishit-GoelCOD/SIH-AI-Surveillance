"""Indian license plate format validation helpers."""

import re

INDIAN_PLATE_PATTERNS = [
    r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$",  # standard: MH12AB1234
    r"^\d{2}BH\d{4}[A-Z]{1,2}$",  # Bharat series: 22BH6517A
]


def is_valid_indian_plate(text: str) -> bool:
    return any(re.match(p, text) for p in INDIAN_PLATE_PATTERNS)


def plate_quality_label(text: str) -> str:
    if text == "NOT READ":
        return "unread"
    if is_valid_indian_plate(text):
        return "format-valid"
    return "format-uncertain"

"""
enrollment.py
Step 1: Face Enrollment.

IMPROVEMENT: now supports multi-frame sampling from YTF .npz files directly,
sampling ENROLLMENT_FRAMES_PER_PERSON evenly-spaced frames per video and
averaging the resulting embeddings for a more robust reference vector.

Watchlist directory structure supported:
    watchlist/PersonName.jpg          (single flat image)
    watchlist/PersonName/1.jpg        (multiple images, averaged)
"""

import logging
import os
from typing import Dict

import cv2
import numpy as np

from config import (
    WATCHLIST_DIR,
    IMAGE_EXTENSIONS,
    EMBEDDINGS_CACHE_PATH,
    ENROLLMENT_FRAMES_PER_PERSON,
)
from model_loader import get_face_app

logger = logging.getLogger(__name__)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def _iter_watchlist_images():
    """Yields (person_name, image_path) for every reference image in watchlist/."""
    if not os.path.isdir(WATCHLIST_DIR):
        raise FileNotFoundError(f"Watchlist directory not found: {WATCHLIST_DIR}")

    for entry in sorted(os.listdir(WATCHLIST_DIR)):
        full_path = os.path.join(WATCHLIST_DIR, entry)
        if os.path.isdir(full_path):
            person_name = entry
            for fname in sorted(os.listdir(full_path)):
                if fname.lower().endswith(IMAGE_EXTENSIONS):
                    yield person_name, os.path.join(full_path, fname)
        elif entry.lower().endswith(IMAGE_EXTENSIONS):
            yield os.path.splitext(entry)[0], full_path


def enroll_from_npz(npz_path: str, person_name: str) -> None:
    """
    IMPROVEMENT: Samples ENROLLMENT_FRAMES_PER_PERSON evenly-spaced frames
    from a YTF .npz file and saves them into watchlist/person_name/ so that
    enrollment.py's existing multi-image averaging picks them up automatically.
    More reference frames = more robust averaged embedding.
    """
    data = np.load(npz_path)
    frames = data["colorImages"]  # shape: (H, W, 3, num_frames)
    total_frames = frames.shape[3]

    out_dir = os.path.join(WATCHLIST_DIR, person_name)
    os.makedirs(out_dir, exist_ok=True)

    indices = [int(total_frames * i / ENROLLMENT_FRAMES_PER_PERSON)
               for i in range(ENROLLMENT_FRAMES_PER_PERSON)]

    saved = 0
    for idx, frame_i in enumerate(indices):
        frame_rgb = frames[:, :, :, frame_i]
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        out_path = os.path.join(out_dir, f"{idx}.jpg")
        cv2.imwrite(out_path, bgr)
        saved += 1

    logger.info("Saved %d reference frames for '%s' -> %s", saved, person_name, out_dir)


def build_watchlist_index(use_cache: bool = False) -> Dict[str, np.ndarray]:
    """
    Extracts one averaged, L2-normalized embedding per person from watchlist/.

    Args:
        use_cache: load from cached .npz instead of re-running detection.
                   Use True on subsequent runs once your watchlist is stable.

    Returns:
        dict mapping person_name -> 512-d float32 embedding (L2-normalized).
    """
    if use_cache and os.path.exists(EMBEDDINGS_CACHE_PATH):
        logger.info("Loading cached embeddings from %s", EMBEDDINGS_CACHE_PATH)
        data = np.load(EMBEDDINGS_CACHE_PATH, allow_pickle=True)
        index = {name: data[name] for name in data.files}
        logger.info("Loaded %d cached identities: %s", len(index), list(index.keys()))
        return index

    face_app = get_face_app()
    per_person: Dict[str, list] = {}

    for person_name, image_path in _iter_watchlist_images():
        img = cv2.imread(image_path)
        if img is None:
            logger.warning("Unreadable image: %s — skipping.", image_path)
            continue

        faces = face_app.get(img)
        if not faces:
            logger.warning("No face detected in %s — skipping.", image_path)
            continue

        # Use largest face if multiple detected (reference photos should be single-face)
        if len(faces) > 1:
            faces = sorted(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True,
            )

        embedding = faces[0].normed_embedding.astype(np.float32)
        per_person.setdefault(person_name, []).append(embedding)

    if not per_person:
        raise RuntimeError(
            f"No valid faces enrolled from {WATCHLIST_DIR}. "
            "Check that images are readable and contain a visible face."
        )

    watchlist_index: Dict[str, np.ndarray] = {}
    for name, embeddings in per_person.items():
        avg = _l2_normalize(np.mean(embeddings, axis=0).astype(np.float32))
        watchlist_index[name] = avg
        logger.info(
            "Enrolled '%s' from %d reference frame(s).", name, len(embeddings)
        )

    os.makedirs(os.path.dirname(EMBEDDINGS_CACHE_PATH), exist_ok=True)
    np.savez(EMBEDDINGS_CACHE_PATH, **watchlist_index)
    logger.info("Cached embeddings -> %s", EMBEDDINGS_CACHE_PATH)

    return watchlist_index

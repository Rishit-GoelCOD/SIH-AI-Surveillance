"""
recognition.py
Cosine similarity matching against the enrolled watchlist index.
"""

from typing import Dict, Optional, Tuple
import numpy as np
from config import SIMILARITY_THRESHOLD, AUTHORIZED_NAMES


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors. Both are L2-normalized by InsightFace
    already, so this reduces to a dot product. We normalize defensively anyway."""
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b))


def match_face(
    query_embedding: np.ndarray,
    watchlist_index: Dict[str, np.ndarray],
    threshold: float = SIMILARITY_THRESHOLD,
) -> Tuple[str, float, bool]:
    """
    Compares query embedding against every enrolled identity.

    Returns:
        (matched_name, similarity_score, is_authorized)
        matched_name == "Unknown" if best score < threshold.
    """
    best_name  = "Unknown"
    best_score = -1.0

    for name, ref_embedding in watchlist_index.items():
        score = cosine_similarity(query_embedding, ref_embedding)
        if score > best_score:
            best_score = score
            best_name  = name

    if best_score < threshold:
        return "Unknown", best_score, False

    return best_name, best_score, _check_authorized(best_name)


def _check_authorized(name: str) -> bool:
    if AUTHORIZED_NAMES is None:
        return True
    return name in AUTHORIZED_NAMES

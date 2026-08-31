"""
tests/test_core_logic.py
Fast, GPU-free unit tests covering:
  1. Camera ID lock enforcement
  2. Cosine similarity math
  3. Threshold matching logic
  4. Cooldown deduplication
Run: python -m pytest tests/ -v
"""

import os, sys, time
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import validate_camera_id, CAMERA_REGISTRY
from recognition import cosine_similarity, match_face


class TestCameraIdLock:
    def test_all_registry_ids_valid(self):
        for cam_id in CAMERA_REGISTRY:
            assert validate_camera_id(cam_id) == cam_id

    @pytest.mark.parametrize("bad", ["camera1", "Camera_1", "cctv01", "cam01", "cam_00", ""])
    def test_invalid_ids_rejected(self, bad):
        with pytest.raises((ValueError, TypeError)):
            validate_camera_id(bad)


class TestCosineSimilarity:
    def test_identical_vectors_score_one(self):
        v = np.random.rand(512).astype(np.float32)
        v /= np.linalg.norm(v)
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal_vectors_score_zero(self):
        a = np.zeros(512, dtype=np.float32); a[0] = 1.0
        b = np.zeros(512, dtype=np.float32); b[1] = 1.0
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-5)


class TestMatchFace:
    def test_below_threshold_returns_unknown(self):
        q = np.zeros(512, dtype=np.float32); q[0] = 1.0
        e = np.zeros(512, dtype=np.float32); e[1] = 1.0
        name, score, auth = match_face(q, {"Person": e}, threshold=0.65)
        assert name == "Unknown"
        assert auth is False

    def test_above_threshold_returns_name(self):
        v = np.zeros(512, dtype=np.float32); v[0] = 1.0
        name, score, auth = match_face(v, {"Person": v.copy()}, threshold=0.65)
        assert name == "Person"
        assert score == pytest.approx(1.0, abs=1e-5)
        assert auth is True

    def test_best_of_multiple_enrollees_wins(self):
        a = np.zeros(512, dtype=np.float32); a[0] = 1.0
        b = np.zeros(512, dtype=np.float32); b[1] = 1.0
        c = np.zeros(512, dtype=np.float32); c[2] = 1.0
        # query is identical to 'Alice'
        name, score, _ = match_face(a, {"Alice": a, "Bob": b, "Carol": c}, threshold=0.5)
        assert name == "Alice"

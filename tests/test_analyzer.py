import sys
import types

import numpy as np
import pytest

from facewatch.config import AnalyzerConfig


class _FakeRaw:
    def __init__(self, bbox, det_score, emb):
        self.bbox = bbox
        self.det_score = det_score
        self.normed_embedding = emb


class _FakeApp:
    def __init__(self, faces):
        self._faces = faces
    def get(self, image):
        return self._faces
    def prepare(self, **_):
        pass


def _install_fake_insightface(monkeypatch, faces):
    mod = types.ModuleType("insightface.app")
    mod.FaceAnalysis = lambda **_kw: _FakeApp(faces)
    pkg = types.ModuleType("insightface")
    pkg.app = mod
    monkeypatch.setitem(sys.modules, "insightface", pkg)
    monkeypatch.setitem(sys.modules, "insightface.app", mod)
    for name in list(sys.modules):
        if name.startswith("facewatch.analysis"):
            del sys.modules[name]


def test_analyzer_filters_low_score_and_small_faces(monkeypatch):
    emb = np.ones(512, dtype=np.float32)
    faces = [
        _FakeRaw([10, 10, 100, 100], 0.9, emb),   # kept
        _FakeRaw([10, 10, 100, 100], 0.3, emb),   # det_score too low
        _FakeRaw([10, 10, 30, 30], 0.9, emb),     # too small (< 40 px)
    ]
    _install_fake_insightface(monkeypatch, faces)

    from facewatch.analysis import InsightFaceAnalyzer
    analyzer = InsightFaceAnalyzer(AnalyzerConfig(min_det_score=0.6, min_face_px=40))
    out = analyzer.analyze(np.zeros((200, 200, 3), dtype=np.uint8))
    assert len(out) == 1
import numpy as np
import pytest

from facewatch.domain import BBox, Face, Frame, Match
from facewatch.pipeline import CameraPipeline
from facewatch.policy import ConfirmationPolicy, Cooldown
from facewatch.tracking import IoUTracker


class _FakeAnalyzer:
    def __init__(self, faces):
        self._faces = faces
    def analyze(self, image):
        return list(self._faces)


class _FakeMatcher:
    def __init__(self, matches):
        self._matches = matches
    def match(self, embeddings):
        return list(self._matches)
    def reload(self):
        pass


class _RecordingPublisher:
    def __init__(self):
        self.alerts = []
    def submit(self, alert):
        self.alerts.append(alert)


class _EchoRenderer:
    def draw(self, image, detections):
        return image.copy()


def _make_face():
    return Face(BBox(10, 10, 90, 90), np.ones(512, dtype=np.float32), 0.99)


def test_confirmation_emits_single_alert_then_cooldown_blocks():
    face = _make_face()
    match = Match("alice", "Alice", 0.9)
    pub = _RecordingPublisher()
    pipe = CameraPipeline(
        camera_id="cam1",
        analyzer=_FakeAnalyzer([face]),
        matcher=_FakeMatcher([match]),
        tracker=IoUTracker(0.3, 5, 5),
        policy=ConfirmationPolicy(min_hits=3),
        cooldown=Cooldown(seconds=100, clock=lambda: 0.0),
        publisher=pub,
        renderer=_EchoRenderer(),
        process_every_n=1,
    )
    frame = Frame("cam1", np.zeros((120, 120, 3), dtype=np.uint8), 0.0)
    for _ in range(6):
        pipe.process(frame)
    assert len(pub.alerts) == 1
    assert pub.alerts[0].match.entry_id == "alice"


def test_no_alert_below_confirmation_threshold():
    face = _make_face()
    match = Match("alice", "Alice", 0.9)
    pub = _RecordingPublisher()
    pipe = CameraPipeline(
        camera_id="cam1",
        analyzer=_FakeAnalyzer([face]),
        matcher=_FakeMatcher([match]),
        tracker=IoUTracker(0.3, 5, 5),
        policy=ConfirmationPolicy(min_hits=3),
        cooldown=Cooldown(seconds=100, clock=lambda: 0.0),
        publisher=pub,
        renderer=_EchoRenderer(),
    )
    frame = Frame("cam1", np.zeros((120, 120, 3), dtype=np.uint8), 0.0)
    for _ in range(2):
        pipe.process(frame)
    assert pub.alerts == []
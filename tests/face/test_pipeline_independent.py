import numpy as np

from vigil.config import CheckpointConfig
from vigil.domain import BBox, Face, Frame, Match, VoiceMatch
from vigil.face.pipeline import CameraPipeline
from vigil.face.tracking import IoUTracker
from vigil.fusion.coordinator import AlertCorrelator
from vigil.policy import ConfirmationPolicy, Cooldown


class Analyzer:
    def analyze(self, image):
        return [Face(BBox(10, 10, 90, 90), np.ones(512, np.float32), 0.99)]


class Matcher:
    def match(self, embeddings):
        return [Match("alice", "Alice", 0.9)]


class Publisher:
    def __init__(self):
        self.alerts = []

    def submit(self, alert):
        self.alerts.append(alert)


class Renderer:
    def draw(self, image, detections):
        return image.copy()


def make_pipeline(publisher, correlator=None):
    return CameraPipeline(
        "cam",
        Analyzer(),
        Matcher(),
        IoUTracker(history=5),
        ConfirmationPolicy(1),
        Cooldown(30),
        publisher,
        Renderer(),
        correlator=correlator,
        checkpoint_id="cp",
    )


def test_face_alert_fires_at_checkpoint_without_voice():
    publisher = Publisher()
    pipeline = make_pipeline(publisher)
    pipeline.process(Frame("cam", np.zeros((120, 120, 3), np.uint8), 0))
    assert len(publisher.alerts) == 1
    assert publisher.alerts[0].kind == "match"


def test_face_alert_carries_corroborating_score_when_voice_seen():
    checkpoint = {"cp": CheckpointConfig("cp", "cam", "default")}
    correlator = AlertCorrelator(checkpoint)
    correlator.note_voice(
        "cp",
        VoiceMatch("alice", "Alice", 0.8),
        0,
    )
    publisher = Publisher()
    pipeline = make_pipeline(publisher, correlator)
    pipeline.process(Frame("cam", np.zeros((120, 120, 3), np.uint8), 1))
    assert publisher.alerts[0].corroborating_score == 0.8


def test_face_pipeline_publishes_even_when_correlator_is_none():
    publisher = Publisher()
    pipeline = make_pipeline(publisher, None)
    pipeline.process(Frame("cam", np.zeros((120, 120, 3), np.uint8), 0))
    assert publisher.alerts[0].corroborating_score is None

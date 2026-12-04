import numpy as np

from vigil.config import CheckpointConfig
from vigil.domain import BBox, Face, Frame, Match
from vigil.face.pipeline import CameraPipeline
from vigil.face.tracking import IoUTracker
from vigil.fusion.coordinator import DualBiometricCoordinator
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


def test_require_dual_suppresses_single_face_alert():
    publisher = Publisher()
    checkpoint = CheckpointConfig("cp", "cam", "default", require_dual=True)
    coordinator = DualBiometricCoordinator(
        {"cp": checkpoint},
        Cooldown(30),
    )
    coordinator.bind_publisher(publisher)
    pipeline = CameraPipeline(
        "cam",
        Analyzer(),
        Matcher(),
        IoUTracker(history=5),
        ConfirmationPolicy(1),
        Cooldown(30),
        publisher,
        Renderer(),
        coordinator=coordinator,
        checkpoint_id="cp",
    )
    pipeline.process(Frame("cam", np.zeros((120, 120, 3), np.uint8), 0))
    assert publisher.alerts == []

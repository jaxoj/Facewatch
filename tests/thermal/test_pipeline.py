import numpy as np

from vigil.config import GeofenceConfig
from vigil.domain import BBox, Frame, PersonDetection
from vigil.face.tracking import IoUTracker
from vigil.geofence import GeofencePolicy
from vigil.policy import Cooldown
from vigil.thermal.pipeline import ThermalPipeline


class FakeDetector:
    def detect(self, image):
        return [PersonDetection(BBox(40, 40, 60, 90), 0, 0.0)]


class Publisher:
    def __init__(self):
        self.alerts = []

    def submit(self, alert):
        self.alerts.append(alert)


def test_thermal_pipeline_alert_and_cooldown():
    zone = {
        "id": "perimeter",
        "camera_id": "thermal",
        "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    }
    geofence = GeofencePolicy(GeofenceConfig(zones=[zone]))
    publisher = Publisher()
    tracker = IoUTracker()
    pipeline = ThermalPipeline(
        "thermal",
        FakeDetector(),
        tracker,
        geofence,
        Cooldown(30),
        publisher,
    )
    frame = Frame("thermal", np.zeros((100, 100), np.uint8), 1.0)
    rendered = pipeline.process(frame)
    pipeline.process(frame)
    assert rendered.shape == (100, 100, 3)
    assert len(publisher.alerts) == 1


def test_visualize_called_once_per_process():
    zone = {
        "id": "perimeter",
        "camera_id": "thermal",
        "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    }
    geofence = GeofencePolicy(GeofenceConfig(zones=[zone]))
    publisher = Publisher()
    tracker = IoUTracker()
    pipeline = ThermalPipeline(
        "thermal",
        FakeDetector(),
        tracker,
        geofence,
        Cooldown(30),
        publisher,
    )
    calls = 0
    original = pipeline._visualize

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    pipeline._visualize = counted
    frame = Frame("thermal", np.zeros((100, 100), np.uint8), 1.0)
    pipeline.process(frame)
    assert calls == 1

import time

import numpy as np

from vigil.config import CheckpointConfig
from vigil.domain import BBox, Match, VoiceMatch
from vigil.fusion.coordinator import DualBiometricCoordinator
from vigil.policy import Cooldown


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Publisher:
    def __init__(self):
        self.alerts = []

    def submit(self, alert):
        time.sleep(0.01)
        self.alerts.append(alert)


def setup():
    clock = Clock()
    pub = Publisher()
    cp = CheckpointConfig("cp", "cam", "default", dual_window_s=6, require_dual=True)
    coord = DualBiometricCoordinator({"cp": cp}, Cooldown(30, clock), clock)
    coord.bind_publisher(pub)
    ctx = {
        "camera_id": "cam",
        "bbox": BBox(1, 1, 10, 10),
        "timestamp": 0.0,
        "image": np.zeros((20, 20, 3), np.uint8),
    }
    return clock, pub, coord, ctx


def test_face_then_voice_fires_dual():
    _, pub, coord, ctx = setup()
    face = Match("alice", "Alice", 0.9)
    coord.register_face("cp", face, ctx)
    coord.register_voice("cp", VoiceMatch("alice", "Alice", 0.8), 1)
    assert len(pub.alerts) == 1


def test_voice_then_face_fires_dual():
    _, pub, coord, ctx = setup()
    coord.register_voice("cp", VoiceMatch("alice", "Alice", 0.8), 1)
    coord.register_face("cp", Match("alice", "Alice", 0.9), ctx)
    assert len(pub.alerts) == 1


def test_voice_outside_window_is_ignored():
    clock, pub, coord, ctx = setup()
    coord.register_voice("cp", VoiceMatch("alice", "Alice", 0.8), 0)
    clock.now = 7
    coord.register_face("cp", Match("alice", "Alice", 0.9), ctx)
    assert pub.alerts == []


def test_different_entry_ids_do_not_combine():
    _, pub, coord, ctx = setup()
    coord.register_face("cp", Match("alice", "Alice", 0.9), ctx)
    coord.register_voice("cp", VoiceMatch("bob", "Bob", 0.8), 1)
    assert pub.alerts == []


def test_stale_entries_pruned():
    clock, _, coord, ctx = setup()
    coord.register_face("cp", Match("alice", "Alice", 0.9), ctx)
    clock.now = 7
    coord.register_voice("cp", VoiceMatch("bob", "Bob", 0.8), 7)
    assert len(coord._faces["cp"]) == 0

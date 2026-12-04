import numpy as np

from vigil.config import CheckpointConfig
from vigil.domain import Match, VoiceMatch
from vigil.fusion.coordinator import AlertCorrelator


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def setup(clock=None):
    clock = clock or Clock()
    checkpoint = CheckpointConfig(
        "cp", "cam", "default", correlation_window_s=6
    )
    return clock, AlertCorrelator({"cp": checkpoint}, clock)


def test_note_face_returns_none_without_prior_voice():
    _, correlator = setup()
    assert correlator.note_face("cp", Match("alice", "Alice", 0.9), 1) is None


def test_note_face_returns_corroboration_when_voice_preceded():
    _, correlator = setup()
    correlator.note_voice("cp", VoiceMatch("alice", "Alice", 0.8), 1)
    result = correlator.note_face("cp", Match("alice", "Alice", 0.9), 2)
    assert result is not None
    assert result.score == 0.8


def test_note_voice_returns_corroboration_when_face_preceded():
    _, correlator = setup()
    correlator.note_face("cp", Match("alice", "Alice", 0.9), 1)
    result = correlator.note_voice("cp", VoiceMatch("alice", "Alice", 0.8), 2)
    assert result is not None
    assert result.score == 0.9


def test_mismatched_entry_ids_do_not_corroborate():
    _, correlator = setup()
    correlator.note_voice("cp", VoiceMatch("bob", "Bob", 0.8), 1)
    assert correlator.note_face("cp", Match("alice", "Alice", 0.9), 2) is None


def test_entries_outside_window_are_pruned_and_not_returned():
    clock, correlator = setup()
    correlator.note_voice("cp", VoiceMatch("alice", "Alice", 0.8), 0)
    assert correlator.note_face("cp", Match("alice", "Alice", 0.9), 7) is None


def test_note_frame_and_last_frame_roundtrip():
    _, correlator = setup()
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    correlator.note_frame("cam", frame)
    assert correlator.last_frame("cam") is frame


def test_correlator_has_no_publisher_attribute():
    _, correlator = setup()
    assert not hasattr(correlator, "_publisher")


def test_correlator_never_raises_on_repeated_events():
    _, correlator = setup()
    for timestamp in range(20):
        correlator.note_face("cp", Match("alice", "Alice", 0.9), timestamp)
        correlator.note_voice("cp", VoiceMatch("alice", "Alice", 0.8), timestamp)

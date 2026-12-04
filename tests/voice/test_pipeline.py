import numpy as np

from vigil.config import CheckpointConfig
from vigil.domain import AudioChunk, VoiceEmbedding, VoiceMatch
from vigil.fusion.coordinator import AlertCorrelator
from vigil.voice.pipeline import VoicePipeline


class Source:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def read(self, timeout=0):
        return self.chunks.pop(0) if self.chunks else None


class Analyzer:
    def embed(self, samples, sample_rate):
        vector = np.ones(192, dtype=np.float32)
        return VoiceEmbedding(vector / np.linalg.norm(vector), 2.0, sample_rate)


class Matcher:
    def match(self, embedding):
        return VoiceMatch("alice", "Alice", 0.8)


class Publisher:
    def __init__(self):
        self.alerts = []

    def submit(self, alert):
        self.alerts.append(alert)


def chunk():
    return AudioChunk("cp", np.zeros(32000, dtype=np.float32), 16000, 1.0)


def test_voice_pipeline_publishes_kind_voice():
    publisher = Publisher()
    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk()]), Analyzer(), Matcher(), publisher
    )
    pipeline.tick()
    assert publisher.alerts[0].kind == "voice"


def test_voice_pipeline_attaches_last_frame():
    checkpoint = {"cp": CheckpointConfig("cp", "cam", "default")}
    correlator = AlertCorrelator(checkpoint)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    correlator.note_frame("cam", frame)
    publisher = Publisher()
    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk()]), Analyzer(), Matcher(),
        publisher, correlator
    )
    pipeline.tick()
    assert publisher.alerts[0].image is frame


def test_voice_pipeline_without_correlator_publishes_with_image_none():
    publisher = Publisher()
    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk()]), Analyzer(), Matcher(), publisher
    )
    pipeline.tick()
    assert publisher.alerts[0].image is None
    assert publisher.alerts[0].bbox is None


def test_voice_pipeline_attaches_corroborating_score_when_face_preceded():
    from vigil.domain import Match

    checkpoint = {"cp": CheckpointConfig("cp", "cam", "default")}
    correlator = AlertCorrelator(checkpoint)
    correlator.note_face(
        "cp", Match("alice", "Alice", 0.9), 0.5
    )
    publisher = Publisher()
    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk()]), Analyzer(), Matcher(),
        publisher, correlator
    )
    pipeline.tick()
    assert publisher.alerts[0].corroborating_score == 0.9

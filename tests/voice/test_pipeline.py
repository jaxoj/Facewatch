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


def test_tick_increments_chunks_seen():
    publisher = Publisher()
    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk(), chunk(), chunk()]),
        Analyzer(), Matcher(), publisher
    )

    pipeline.tick()

    assert pipeline.stats() == (
        "chunks_in=3 attempts=3 vad=0 below=0 suppressed=0 matched=3"
    )


def test_tick_logs_match_at_info(caplog):
    publisher = Publisher()
    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk()]), Analyzer(), Matcher(), publisher
    )

    with caplog.at_level("INFO", logger="vigil.voice.pipeline"):
        pipeline.tick()

    assert "VOICE MATCH" in caplog.text


def test_tick_logs_vad_rejection_at_debug(caplog):
    class RejectingAnalyzer:
        def embed(self, samples, sample_rate):
            return None

    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk()]), RejectingAnalyzer(), Matcher(), Publisher()
    )

    with caplog.at_level("DEBUG", logger="vigil.voice.pipeline"):
        pipeline.tick()

    assert "VAD rejected" in caplog.text


def test_tick_logs_below_threshold_at_debug(caplog):
    class NoMatch:
        def match(self, embedding):
            return None

    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk()]), Analyzer(), NoMatch(), Publisher()
    )

    with caplog.at_level("DEBUG", logger="vigil.voice.pipeline"):
        pipeline.tick()

    assert "below threshold" in caplog.text

def test_pipeline_rejects_short_chunks_when_min_duration_exceeded():
    """Regression guard: a 500ms chunk must not silently pass through to a
    below-threshold counter when the analyzer's min_duration_s is 1.0s."""
    from vigil.config import VoiceAnalyzerConfig
    from vigil.voice.analyzer import SpeechBrainVoiceAnalyzer

    # Bypass heavyweight model loading; short clips are rejected before inference.
    analyzer = SpeechBrainVoiceAnalyzer.__new__(SpeechBrainVoiceAnalyzer)
    analyzer._cfg = VoiceAnalyzerConfig(min_duration_s=1.0)
    # 500ms of a synthetic tone — below the 1.0s minimum
    short_clip = np.sin(2 * np.pi * 440 * np.arange(8000) / 16000).astype(np.float32) * 0.3
    assert analyzer.embed(short_clip, 16000) is None, (
        "500ms chunk should be rejected by min_duration_s=1.0 — if this "
        "assertion fails, the VoicePipeline will silently reject all audio"
    )


def test_pipeline_embeds_full_buffer_not_just_last_chunk():
    """Regression guard: embed() must receive self._buffer, not chunk.samples.

    A pipeline that embeds only the last 500ms chunk underperforms on every
    real speaker (live score ~0.53 vs enrollment ~0.85) while reporting
    counters as if the full 1.5s buffer had been used. The 3:1 chunk:attempt
    ratio is the tell.
    """
    from unittest.mock import MagicMock

    captured = []

    class RecordingAnalyzer:
        def embed(self, samples, sample_rate):
            captured.append(len(samples))
            return None

    class FakeSource:
        checkpoint_id = "cp"

        def __init__(self):
            self._call = 0
            self._chunks = [
                MagicMock(
                    samples=np.zeros(8000, np.float32),
                    sample_rate=16000,
                    timestamp=float(i) * 0.5,
                )
                for i in range(3)
            ]

        def read(self, timeout=0):
            if self._call >= len(self._chunks):
                return None
            chunk = self._chunks[self._call]
            self._call += 1
            return chunk

    pipe = VoicePipeline(
        checkpoint_id="cp",
        camera_id="cam",
        source=FakeSource(),
        analyzer=RecordingAnalyzer(),
        matcher=MagicMock(),
        publisher=MagicMock(),
    )
    pipe.tick()

    assert len(captured) == 1, (
        f"expected 1 embed call after 1.5s buffer, got {len(captured)}"
    )
    assert captured[0] == 24000, (
        f"embed() received {captured[0]} samples; "
        "the full 1.5s buffer is 24000 samples at 16kHz - "
        "the last 500ms chunk is 8000"
    )


def test_pipeline_uses_buffer_start_timestamp_for_alert():
    publisher = Publisher()
    chunks = [
        AudioChunk("cp", np.zeros(8000, dtype=np.float32), 16000, timestamp)
        for timestamp in (10.0, 10.5, 11.0)
    ]
    pipeline = VoicePipeline(
        "cp", "cam", Source(chunks), Analyzer(), Matcher(), publisher
    )

    pipeline.tick()

    assert publisher.alerts[0].timestamp == 10.0


def test_pipeline_cooldown_suppresses_repeated_matches():
    from vigil.policy import Cooldown

    now = [0.0]
    source = Source([
        AudioChunk("cp", np.zeros(8000, dtype=np.float32), 16000, timestamp)
        for timestamp in (10.0, 10.5, 11.0)
    ])
    publisher = Publisher()
    pipeline = VoicePipeline(
        "cp",
        "cam",
        source,
        Analyzer(),
        Matcher(),
        publisher,
        cooldown=Cooldown(5.0, clock=lambda: now[0]),
    )

    pipeline.tick()
    assert len(publisher.alerts) == 1

    source.chunks.extend(
        AudioChunk("cp", np.zeros(8000, dtype=np.float32), 16000, timestamp)
        for timestamp in (11.5, 12.0, 12.5)
    )
    pipeline.tick()
    assert len(publisher.alerts) == 1
    assert pipeline._suppressed == 1
    assert pipeline.stats() == (
        "chunks_in=6 attempts=2 vad=0 below=0 suppressed=1 matched=1"
    )

    now[0] = 6.0
    source.chunks.extend(
        AudioChunk("cp", np.zeros(8000, dtype=np.float32), 16000, timestamp)
        for timestamp in (13.0, 13.5, 14.0)
    )
    pipeline.tick()

    assert len(publisher.alerts) == 2
    assert pipeline._suppressed == 1
    assert pipeline.stats() == (
        "chunks_in=9 attempts=3 vad=0 below=0 suppressed=1 matched=2"
    )


def test_pipeline_cooldown_accepts_none():
    publisher = Publisher()
    pipeline = VoicePipeline(
        "cp", "cam", Source([chunk()]), Analyzer(), Matcher(), publisher,
        cooldown=None,
    )

    pipeline.tick()

    assert len(publisher.alerts) == 1
    assert pipeline._suppressed == 0
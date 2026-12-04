import sys
from types import ModuleType

import numpy as np
import pytest

from vigil.config import VoiceAnalyzerConfig
from vigil.voice.analyzer import SpeechBrainVoiceAnalyzer


@pytest.fixture
def analyzer(monkeypatch):
    speechbrain = ModuleType("speechbrain")
    inference = ModuleType("speechbrain.inference")
    speaker = ModuleType("speechbrain.inference.speaker")

    class Stub:
        @classmethod
        def from_hparams(cls, **kwargs):
            stub = cls()
            stub.vector = np.arange(192, dtype=np.float32) + 1.0
            stub.encode_batch = lambda samples: stub.vector
            return stub

    speaker.EncoderClassifier = Stub
    speechbrain.inference = inference
    inference.speaker = speaker
    monkeypatch.setitem(sys.modules, "speechbrain", speechbrain)
    monkeypatch.setitem(sys.modules, "speechbrain.inference", inference)
    monkeypatch.setitem(sys.modules, "speechbrain.inference.speaker", speaker)
    return SpeechBrainVoiceAnalyzer(VoiceAnalyzerConfig())


def test_embed_rejects_silent_clip(analyzer):
    assert analyzer.embed(np.zeros(8000, np.float32), 16000) is None


def test_embed_rejects_short_clip(analyzer):
    samples = np.random.default_rng(0).uniform(-0.5, 0.5, 8000).astype(np.float32)
    assert analyzer.embed(samples, 16000) is None


def test_embed_trims_leading_and_trailing_silence(analyzer):
    tone = np.full(32000, 0.5, np.float32)
    samples = np.concatenate([
        np.zeros(8000, np.float32), tone, np.zeros(8000, np.float32)
    ])
    result = analyzer.embed(samples, 16000)
    assert result is not None
    assert result.duration_s == pytest.approx(2.0, abs=0.1)


def test_embed_truncates_long_clip(analyzer):
    result = analyzer.embed(np.full(160000, 0.5, np.float32), 16000)
    assert result is not None
    assert result.duration_s == pytest.approx(analyzer._cfg.max_duration_s)


def test_embed_returns_unit_norm_float32(analyzer):
    result = analyzer.embed(np.full(32000, 0.5, np.float32), 16000)
    assert result is not None
    assert result.samples.shape == (192,)
    assert result.samples.dtype == np.float32
    assert np.linalg.norm(result.samples) == pytest.approx(1.0)


@pytest.mark.parametrize("sample_rate", [8000, 44100, 48000])
def test_embed_resamples(analyzer, sample_rate):
    duration = 32000
    samples = np.full(int(duration * sample_rate / 16000), 0.5, np.float32)
    result = analyzer.embed(samples, sample_rate)
    assert result is not None
    assert result.sample_rate == 16000

import sys

import numpy as np
import pytest

from vigil.domain import VoiceEmbedding, VoiceWatchlistEntry
from vigil.face.enrollment import EnrollmentError
from vigil.voice.enrollment import VoiceEnroller, _load_wav


class FakeAnalyzer:
    def __init__(self, embeddings=None):
        self.embeddings = embeddings
        self.calls = 0

    def embed(self, samples, sample_rate):
        if self.embeddings is not None:
            embedding = self.embeddings[self.calls]
        else:
            embedding = np.ones(192, dtype=np.float32)
            embedding /= np.linalg.norm(embedding)
        self.calls += 1
        if embedding is None:
            return None
        return VoiceEmbedding(embedding, 2.0, sample_rate)


class FakeRepo:
    def __init__(self, entries=None):
        self.entries = {entry.id: entry for entry in entries or []}
        self.add_calls = []

    def has(self, entry_id):
        return entry_id in self.entries

    def add(self, entry, force=False):
        self.add_calls.append((entry, force))
        self.entries[entry.id] = entry


def unit_vector(index=0):
    vector = np.zeros(192, dtype=np.float32)
    vector[index] = 1.0
    return vector


def test_enroll_single_clip_persists_entry(monkeypatch):
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )
    analyzer = FakeAnalyzer()
    repo = FakeRepo()
    entry = VoiceEnroller(analyzer, repo).enroll("01", "Jane Doe", ["one.wav"])
    assert entry.id == "01"
    assert analyzer.calls == 1
    assert len(repo.entries) == 1


def test_enroll_averages_multiple_clips(monkeypatch):
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )
    vectors = [unit_vector(0), unit_vector(1), unit_vector(2)]
    analyzer = FakeAnalyzer(vectors)
    repo = FakeRepo()
    entry = VoiceEnroller(analyzer, repo).enroll(
        "01", "Jane Doe", ["one.wav", "two.wav", "three.wav"]
    )
    expected = np.mean(vectors, axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(entry.embedding, expected)
    assert analyzer.calls == 3


def test_enroll_rejects_duplicate_id_without_force(monkeypatch):
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )
    existing = VoiceWatchlistEntry("01", "Existing", unit_vector())
    repo = FakeRepo([existing])
    with pytest.raises(EnrollmentError, match="already exists"):
        VoiceEnroller(FakeAnalyzer(), repo).enroll("01", "Jane", ["one.wav"])
    assert set(repo.entries) == {"01"}


def test_enroll_overwrites_with_force(monkeypatch):
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )
    existing = VoiceWatchlistEntry("01", "Existing", unit_vector())
    repo = FakeRepo([existing])
    entry = VoiceEnroller(FakeAnalyzer(), repo).enroll(
        "01", "Jane", ["one.wav"], force=True
    )
    assert len(repo.entries) == 1
    assert repo.entries["01"] is entry
    assert repo.entries["01"].name == "Jane"


def test_enroll_rejects_silent_clip(monkeypatch):
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )
    repo = FakeRepo()
    analyzer = FakeAnalyzer([None])
    with pytest.raises(EnrollmentError, match="No usable speech"):
        VoiceEnroller(analyzer, repo).enroll("01", "Jane", ["one.wav"])
    assert repo.entries == {}


def test_enroll_warns_on_low_pairwise_similarity(monkeypatch, caplog):
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )
    repo = FakeRepo()
    vectors = [unit_vector(0), unit_vector(1), unit_vector(2)]
    with caplog.at_level("WARNING"):
        VoiceEnroller(FakeAnalyzer(vectors), repo).enroll(
            "01", "Jane", ["one.wav", "two.wav", "three.wav"]
        )
    assert "low pairwise similarity" in caplog.text


def test_enroll_stamps_model_name(monkeypatch):
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )
    repo = FakeRepo()
    entry = VoiceEnroller(FakeAnalyzer(), repo, model_name="m").enroll(
        "01", "Jane", ["one.wav"]
    )
    assert entry.model == "m"
    assert repo.entries["01"].model == "m"


def test_load_wav_raises_enrollment_error_without_librosa(monkeypatch):
    monkeypatch.setitem(sys.modules, "librosa", None)
    with pytest.raises(EnrollmentError, match="voice.*extra"):
        _load_wav("x.wav")

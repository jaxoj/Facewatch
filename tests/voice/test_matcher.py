
import numpy as np

from vigil.domain import VoiceEmbedding, VoiceWatchlistEntry
from vigil.voice.matcher import VoiceWatchlistMatcher


class Repo:
    def __init__(self):
        self.entries = []

    def list_all(self):
        return list(self.entries)


def _embedding(seed=0):
    rng = np.random.default_rng(seed)
    value = rng.normal(size=192).astype(np.float32)
    value /= np.linalg.norm(value)
    return value


def test_empty_repository_returns_none():
    matcher = VoiceWatchlistMatcher(Repo(), 0.55)
    assert matcher.match(VoiceEmbedding(_embedding(), 2.0, 16000)) is None


def test_above_threshold_returns_match():
    repo = Repo()
    vector = _embedding()
    repo.entries.append(VoiceWatchlistEntry("v1", "Alice", vector))
    matcher = VoiceWatchlistMatcher(repo, 0.55)
    match = matcher.match(VoiceEmbedding(vector, 2.0, 16000))
    assert match is not None
    assert match.entry_id == "v1"
    assert match.score == 1.0


def test_model_mismatch_skips_entry(caplog):
    repo = Repo()
    repo.entries.append(VoiceWatchlistEntry("v1", "Alice", _embedding(), model="a"))
    matcher = VoiceWatchlistMatcher(repo, 0.55, expected_model="b")
    assert matcher.match(VoiceEmbedding(_embedding(), 2.0, 16000)) is None


def test_reload_picks_up_new_entry():
    repo = Repo()
    matcher = VoiceWatchlistMatcher(repo, 0.55)
    vector = _embedding()
    repo.entries.append(VoiceWatchlistEntry("v2", "Bob", vector))
    matcher.reload()
    assert matcher.match(VoiceEmbedding(vector, 2.0, 16000)).entry_id == "v2"


def test_below_threshold_returns_none():
    repo = Repo()
    enrolled = _embedding(0)
    repo.entries.append(VoiceWatchlistEntry("v1", "Alice", enrolled))
    matcher = VoiceWatchlistMatcher(repo, 0.99)
    assert matcher.match(VoiceEmbedding(-enrolled, 2.0, 16000)) is None

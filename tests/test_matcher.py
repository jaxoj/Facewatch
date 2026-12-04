import numpy as np

from facewatch.domain import WatchlistEntry
from facewatch.matcher import WatchlistMatcher
from facewatch.repository import SQLiteWatchlistRepository


def _emb():
    return np.ones(512, dtype=np.float32) / np.sqrt(512)


def _seed(repo):
    repo.add(WatchlistEntry("a", "Alice", _emb(), {}, "buffalo_l", 1))
    repo.add(WatchlistEntry("b", "Bob", _emb(), {}, "buffalo_s", 1))


def test_matcher_skips_model_mismatch(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    _seed(repo)
    m = WatchlistMatcher(repo, 0.45, "numpy", expected_model="buffalo_l")
    assert [e.id for e in m._entries] == ["a"]


def test_matcher_keeps_untagged_entries(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    repo.add(WatchlistEntry("legacy", "Legacy", _emb(), {}, "", 0))
    m = WatchlistMatcher(repo, 0.45, "numpy", expected_model="buffalo_l")
    assert [e.id for e in m._entries] == ["legacy"]


def test_matcher_empty_index_returns_none(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    m = WatchlistMatcher(repo, 0.45, "numpy", expected_model="buffalo_l")
    out = m.match([_emb()])
    assert out == [None]
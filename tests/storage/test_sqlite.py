import sqlite3

import numpy as np
import pytest

from vigil.domain import VoiceWatchlistEntry, WatchlistEntry
from vigil.storage.sqlite import (
    SQLiteVoiceRepository,
    SQLiteWatchlistRepository,
)


def _emb():
    return np.ones(512, dtype=np.float32) / np.sqrt(512)


def test_rejects_wrong_shape(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    with pytest.raises(ValueError, match="shape"):
        repo.add(WatchlistEntry("x", "X", np.zeros(128, dtype=np.float32), {}, "m", 1))


def test_rejects_non_finite(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    bad = _emb()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        repo.add(WatchlistEntry("x", "X", bad, {}, "m", 1))


def test_rejects_zero_norm(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    with pytest.raises(ValueError, match="zero norm"):
        repo.add(WatchlistEntry("x", "X", np.zeros(512, dtype=np.float32), {}, "m", 1))


def test_duplicate_requires_force(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    repo.add(WatchlistEntry("x", "X", _emb(), {}, "m", 1))
    with pytest.raises(sqlite3.IntegrityError):
        repo.add(WatchlistEntry("x", "Y", _emb(), {}, "m", 1))
    repo.add(WatchlistEntry("x", "Y", _emb(), {}, "m", 1), force=True)
    assert repo.list_all()[0].name == "Y"


def test_has(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    assert not repo.has("x")
    repo.add(WatchlistEntry("x", "X", _emb(), {}, "m", 1))
    assert repo.has("x")


def test_list_all_skips_bad_rows(tmp_path):
    path = str(tmp_path / "w.db")
    repo = SQLiteWatchlistRepository(path)
    repo.add(WatchlistEntry("good", "Good", _emb(), {}, "m", 1))
    with sqlite3.connect(path) as c:
        c.execute(
            "INSERT INTO watchlist (id, name, embedding, meta, created_at, model, schema_version) "
            "VALUES (?,?,?,?,?,?,?)",
            ("bad", "Bad", np.zeros(10, dtype=np.float32).tobytes(), "{}", 0, "m", 1),
        )
        c.commit()
    entries = repo.list_all()
    assert [e.id for e in entries] == ["good"]


def test_model_column_persisted(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    repo.add(WatchlistEntry("x", "X", _emb(), {}, "buffalo_l", 1))
    assert repo.list_all()[0].model == "buffalo_l"


def voice_entry(entry_id="v1", embedding=None):
    if embedding is None:
        embedding = np.arange(192, dtype=np.float32) + 1
        embedding /= np.linalg.norm(embedding)
    return VoiceWatchlistEntry(entry_id, "Voice", embedding)


def test_add_and_list_roundtrip():
    repo = SQLiteVoiceRepository(":memory:")
    original = voice_entry()
    repo.add(original)
    listed = repo.list_all()
    assert np.array_equal(listed[0].embedding, original.embedding.copy())


@pytest.mark.parametrize("shape", [(256,), (192, 1)])
def test_add_rejects_wrong_shape(shape):
    repo = SQLiteVoiceRepository(":memory:")
    with pytest.raises(ValueError):
        repo.add(voice_entry(embedding=np.ones(shape, np.float32)))


def test_add_rejects_non_finite():
    embedding = np.ones(192, np.float32)
    embedding[0] = np.nan
    with pytest.raises(ValueError):
        SQLiteVoiceRepository(":memory:").add(
            voice_entry(embedding=embedding)
        )


def test_add_rejects_zero_norm():
    with pytest.raises(ValueError):
        SQLiteVoiceRepository(":memory:").add(
            voice_entry(embedding=np.zeros(192, np.float32))
        )


def test_force_overwrites_and_duplicate_raises(tmp_path):
    repo = SQLiteVoiceRepository(str(tmp_path / "voice.db"))
    repo.add(voice_entry())
    replacement = VoiceWatchlistEntry(
        "v1",
        "Replacement",
        np.eye(192, dtype=np.float32)[0],
    )
    repo.add(replacement, force=True)
    assert repo.list_all()[0].name == "Replacement"
    with pytest.raises(sqlite3.IntegrityError):
        repo.add(voice_entry())


def test_remove_missing_and_memory_database(tmp_path):
    repo = SQLiteVoiceRepository(":memory:")
    assert repo.remove("missing") is False
    repo.add(voice_entry())
    assert len(repo.list_all()) == 1


def test_list_all_skips_corrupt_row(tmp_path):
    repo = SQLiteVoiceRepository(str(tmp_path / "voice.db"))
    repo.add(voice_entry())
    with repo._conn() as conn:
        conn.execute(
            "UPDATE voice_watchlist SET embedding=? WHERE id='v1'",
            (np.zeros(8, np.float32).tobytes(),),
        )
    assert repo.list_all() == []


def test_voice_and_face_tables_are_independent(tmp_path):
    path = str(tmp_path / "shared.db")
    face = SQLiteWatchlistRepository(path)
    voice = SQLiteVoiceRepository(path)
    voice.add(voice_entry())
    assert face.list_all() == []
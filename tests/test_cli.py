import argparse
import inspect
import sqlite3

import numpy as np
import pytest

import vigil.cli as cli_mod
from vigil.cli import _parser, main
from vigil.domain import VoiceEmbedding, VoiceWatchlistEntry


def test_config_error_returns_1(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("bogus: 1\n")
    assert main(["--config", str(p), "list"]) == 1


def test_missing_env_var_returns_1(tmp_path, monkeypatch):
    monkeypatch.delenv("FW_MISSING", raising=False)
    p = tmp_path / "c.yaml"
    p.write_text("watchlist:\n  db_path: ${FW_MISSING}\n")
    assert main(["--config", str(p), "list"]) == 1


def test_enroll_existing_id_returns_1(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from vigil.domain import WatchlistEntry
    from vigil.storage.sqlite import SQLiteWatchlistRepository

    # Replace the real analyzer with a stub so no InsightFace model download
    # is attempted. The duplicate-id check happens in Enroller.enroll() before
    # the analyzer is ever called, so this stub is never invoked.
    class _StubAnalyzer:
        def __init__(self, *_args, **_kwargs):
            pass
        def analyze(self, _image):
            raise AssertionError("analyzer should not be called for a duplicate id")

    import vigil.face.analyzer as analysis_mod
    monkeypatch.setattr(analysis_mod, "InsightFaceAnalyzer", _StubAnalyzer)

    db = tmp_path / "w.db"
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"watchlist:\n  db_path: {db}\nanalyzer:\n  model_name: m\n")

    emb = np.ones(512, dtype=np.float32) / np.sqrt(512)
    SQLiteWatchlistRepository(str(db)).add(WatchlistEntry("x", "X", emb, {}, "m", 1))

    img = tmp_path / "i.jpg"
    cv2.imwrite(str(img), np.zeros((60, 60, 3), dtype=np.uint8))

    rc = main(["--config", str(cfg), "enroll", "--id", "x",
               "--name", "Y", str(img)])
    assert rc == 1


def test_every_registered_subcommand_has_a_dispatch_branch():
    source = inspect.getsource(cli_mod._dispatch)
    parser = _parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name in action.choices:
                assert f'"{name}"' in source or f"'{name}'" in source


def test_enroll_voice_writes_to_db(tmp_path, monkeypatch):
    class FakeAnalyzer:
        def embed(self, samples, sample_rate):
            vector = np.ones(192, dtype=np.float32)
            return VoiceEmbedding(
                vector / np.linalg.norm(vector), 2.0, sample_rate
            )

    monkeypatch.setattr(
        "vigil.voice.analyzer.SpeechBrainVoiceAnalyzer",
        lambda cfg: FakeAnalyzer(),
    )
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )

    db = tmp_path / "watchlist.db"
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"voice_watchlist:\n  db_path: {db}\n"
        "voice_analyzer:\n  sample_rate: 16000\n"
    )

    rc = cli_mod.main([
        "--config", str(cfg), "enroll-voice",
        "--id", "01", "--name", "Jane Doe", "fake.wav",
    ])
    assert rc == 0

    rows = sqlite3.connect(db).execute(
        "SELECT id, name FROM voice_watchlist"
    ).fetchall()
    assert rows == [("01", "Jane Doe")]


def test_list_voices_reads_enrolled_rows(tmp_path, capsys):
    from vigil.storage.sqlite import SQLiteVoiceRepository

    db = tmp_path / "watchlist.db"
    repo = SQLiteVoiceRepository(str(db))
    vector = np.ones(192, dtype=np.float32)
    repo.add(
        VoiceWatchlistEntry(
            "01",
            "Jane Doe",
            vector / np.linalg.norm(vector),
        )
    )

    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"voice_watchlist:\n  db_path: {db}\n")

    rc = cli_mod.main(["--config", str(cfg), "list-voices"])
    assert rc == 0
    output = capsys.readouterr().out
    assert "01" in output
    assert "Jane Doe" in output


def test_remove_voice_deletes_row(tmp_path, capsys):
    from vigil.storage.sqlite import SQLiteVoiceRepository

    db = tmp_path / "watchlist.db"
    repo = SQLiteVoiceRepository(str(db))
    vector = np.ones(192, dtype=np.float32)
    repo.add(
        VoiceWatchlistEntry(
            "01",
            "Jane Doe",
            vector / np.linalg.norm(vector),
        )
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"voice_watchlist:\n  db_path: {db}\n")

    rc = cli_mod.main(["--config", str(cfg), "remove-voice", "01"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "Removed"
    assert repo.has("01") is False


def test_enroll_voice_without_camera_env_vars(tmp_path, monkeypatch):
    class FakeAnalyzer:
        def embed(self, samples, sample_rate):
            vector = np.ones(192, dtype=np.float32)
            return VoiceEmbedding(
                vector / np.linalg.norm(vector), 2.0, sample_rate
            )

    monkeypatch.delenv("EAST_DOOR_RTSP", raising=False)
    monkeypatch.setattr(
        "vigil.voice.analyzer.SpeechBrainVoiceAnalyzer",
        lambda cfg: FakeAnalyzer(),
    )
    monkeypatch.setattr(
        "vigil.voice.enrollment._load_wav",
        lambda path: (np.zeros(32000, dtype=np.float32), 16000),
    )

    db = tmp_path / "watchlist.db"
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "cameras:\n"
        "  - id: east\n"
        "    uri: ${EAST_DOOR_RTSP}\n"
        f"voice_watchlist:\n  db_path: {db}\n"
    )
    rc = cli_mod.main([
        "--config", str(cfg), "enroll-voice",
        "--id", "01", "--name", "Jane Doe", "fake.wav",
    ])
    assert rc == 0


def test_run_still_requires_env_vars(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("EAST_DOOR_RTSP", raising=False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "cameras:\n"
        "  - id: east\n"
        "    uri: ${EAST_DOOR_RTSP}\n"
    )
    rc = cli_mod.main(["--config", str(cfg), "run"])
    assert rc == 1
    error = capsys.readouterr().err
    assert "EAST_DOOR_RTSP" in error
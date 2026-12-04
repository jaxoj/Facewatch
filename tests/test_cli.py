import pytest

from facewatch.cli import main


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

    from facewatch.domain import WatchlistEntry
    from facewatch.repository import SQLiteWatchlistRepository

    # Replace the real analyzer with a stub so no InsightFace model download
    # is attempted. The duplicate-id check happens in Enroller.enroll() before
    # the analyzer is ever called, so this stub is never invoked.
    class _StubAnalyzer:
        def __init__(self, *_args, **_kwargs):
            pass
        def analyze(self, _image):
            raise AssertionError("analyzer should not be called for a duplicate id")

    import facewatch.analysis as analysis_mod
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
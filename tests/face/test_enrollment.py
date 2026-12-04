import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from vigil.domain import BBox, Face, WatchlistEntry  # noqa: E402
from vigil.face.enrollment import Enroller, EnrollmentError  # noqa: E402
from vigil.storage.sqlite import SQLiteWatchlistRepository  # noqa: E402


class _FixedAnalyzer:
    def __init__(self, emb):
        self._emb = emb
    def analyze(self, image):
        return [Face(BBox(0, 0, 50, 50), self._emb, 0.99)]


def _emb():
    return np.ones(512, dtype=np.float32) / np.sqrt(512)


def _write_image(path):
    cv2.imwrite(str(path), np.zeros((100, 100, 3), dtype=np.uint8))


def test_existing_id_requires_force(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    repo.add(WatchlistEntry("x", "X", _emb(), {}, "m", 1))
    img = tmp_path / "i.jpg"
    _write_image(img)
    enroller = Enroller(_FixedAnalyzer(_emb()), repo, model_name="m")
    with pytest.raises(EnrollmentError, match="already exists"):
        enroller.enroll("x", "Y", [str(img)])
    enroller.enroll("x", "Y", [str(img)], force=True)
    assert repo.list_all()[0].name == "Y"


def test_enrollment_stamps_model(tmp_path):
    repo = SQLiteWatchlistRepository(str(tmp_path / "w.db"))
    img = tmp_path / "i.jpg"
    _write_image(img)
    entry = Enroller(_FixedAnalyzer(_emb()), repo, model_name="buffalo_l") \
        .enroll("x", "X", [str(img)])
    assert entry.model == "buffalo_l"
    assert repo.list_all()[0].model == "buffalo_l"
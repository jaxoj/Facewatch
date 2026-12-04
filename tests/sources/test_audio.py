import sys

from vigil.sources.audio import MicSource


def test_mic_source_requires_sounddevice(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    source = MicSource("cp", "default")
    try:
        source.start()
        raise AssertionError("start should raise")
    except ImportError as exc:
        assert "voice" in str(exc)


def test_mic_source_read_timeout():
    source = MicSource("cp", "default")
    assert source.read(timeout=0) is None

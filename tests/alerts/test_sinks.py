import json

import numpy as np

from vigil.alerts.sinks import LogSink, SnapshotSink, WebhookSink
from vigil.domain import Alert, Match


def test_log_sink_formats_voice_kind(caplog):
    alert = Alert(
        "cam",
        Match("alice", "Alice", 0.8),
        None,
        1.0,
        None,
        kind="voice",
        corroborating_score=0.9,
    )
    with caplog.at_level("WARNING"):
        LogSink().send(alert)
    assert "kind=voice" in caplog.text
    assert "corroborating=0.900" in caplog.text


def test_snapshot_sink_skips_alert_without_image(tmp_path, caplog):
    alert = Alert(
        "cam", Match("alice", "Alice", 0.8), None, 1.0, None, kind="voice"
    )
    with caplog.at_level("WARNING"):
        SnapshotSink(str(tmp_path)).send(alert)
    assert "without image" in caplog.text


def test_webhook_sink_serializes_corroborating_score(monkeypatch):
    payload = {}

    class Response:
        def close(self):
            pass

    def open_url(request, timeout):
        payload.update(json.loads(request.data))
        return Response()

    monkeypatch.setattr(
        "vigil.alerts.sinks.urllib.request.urlopen",
        open_url,
    )
    alert = Alert(
        "cam",
        Match("alice", "Alice", 0.8),
        None,
        1.0,
        None,
        kind="voice",
        corroborating_score=0.9,
    )
    WebhookSink("http://local").send(alert)
    assert payload["corroborating_score"] == 0.9


def test_webhook_sink_omits_removed_score_field(monkeypatch):
    payload = {}

    class Response:
        def close(self):
            pass

    def open_url(request, timeout):
        payload.update(json.loads(request.data))
        return Response()

    monkeypatch.setattr(
        "vigil.alerts.sinks.urllib.request.urlopen",
        open_url,
    )
    alert = Alert(
        "cam",
        Match("alice", "Alice", 0.8),
        None,
        1.0,
        np.zeros((2, 2, 3), dtype=np.uint8),
        kind="match",
    )
    WebhookSink("http://local").send(alert)
    assert set(payload) == {
        "kind",
        "camera_id",
        "entry_id",
        "name",
        "score",
        "corroborating_score",
        "geofence_id",
        "timestamp",
    }

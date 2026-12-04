"""Concrete alert sink implementations."""

from __future__ import annotations

import json
import logging
import re
import urllib.request
from pathlib import Path

import cv2

from vigil.config import AlertsConfig
from vigil.domain import Alert
from vigil.interfaces import AlertSink

log = logging.getLogger(__name__)


def _safe_name(s: str) -> str:
    return re.sub(r"[^\w.-]", "_", s) or "_"


class LogSink:
    def send(self, alert: Alert) -> None:
        if alert.match is not None:
            log.warning(
                "ALERT kind=%s camera=%s person=%s(%s) "
                "score=%.3f corroborating=%s zone=%s",
                alert.kind,
                alert.camera_id,
                alert.match.name,
                alert.match.entry_id,
                alert.match.score,
                (
                    f"{alert.corroborating_score:.3f}"
                    if alert.corroborating_score is not None
                    else "-"
                ),
                alert.geofence_id or "-",
            )
        else:
            log.warning(
                "PERIMETER camera=%s zone=%s ts=%.1f",
                alert.camera_id,
                alert.geofence_id,
                alert.timestamp,
            )


class SnapshotSink:
    def __init__(self, directory: str):
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)

    def send(self, alert: Alert) -> None:
        if alert.image is None:
            log.warning(
                "Skipping snapshot for %s alert without image (camera=%s, ts=%.1f)",
                alert.kind,
                alert.camera_id,
                alert.timestamp,
            )
            return
        ident = (
            alert.match.entry_id
            if alert.match
            else f"PERIM_{alert.geofence_id or 'zone'}"
        )
        name = (
            f"{int(alert.timestamp * 1000)}_"
            f"{_safe_name(alert.camera_id)}_"
            f"{_safe_name(alert.kind)}_"
            f"{_safe_name(ident)}.jpg"
        )
        name = (
            f"{int(alert.timestamp * 1000)}_"
            f"{_safe_name(alert.camera_id)}_"
            f"{_safe_name(alert.match.entry_id)}.jpg"
        )
        path = self._dir / name
        ok = cv2.imwrite(str(path), alert.image)
        if not ok:
            raise RuntimeError(f"cv2.imwrite failed for {path}")


class WebhookSink:
    def __init__(self, url: str, timeout: float = 5.0):
        self._url, self._timeout = url, timeout

    def send(self, alert: Alert) -> None:
        body = json.dumps(
            {
                "kind": alert.kind,
                "camera_id": alert.camera_id,
                "entry_id": alert.match.entry_id if alert.match else None,
                "name": alert.match.name if alert.match else None,
                "score": alert.match.score if alert.match else None,
                "corroborating_score": alert.corroborating_score,
                "geofence_id": alert.geofence_id,
                "timestamp": alert.timestamp,
            }
        ).encode()
        req = urllib.request.Request(
            self._url, body, {"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=self._timeout).close()


class CompositeSink:
    def __init__(self, sinks: list[AlertSink]):
        self._sinks = sinks
        if not sinks:
            log.warning("CompositeSink has no sinks; alerts will be discarded")

    def send(self, alert: Alert) -> None:
        for sink in self._sinks:
            try:
                sink.send(alert)
            except Exception:
                log.exception("Alert sink %s failed", type(sink).__name__)


def build_sink(cfg: AlertsConfig) -> AlertSink:
    sinks: list[AlertSink] = []
    if cfg.log:
        sinks.append(LogSink())
    if cfg.snapshot_dir:
        sinks.append(SnapshotSink(cfg.snapshot_dir))
    if cfg.webhook_url:
        sinks.append(WebhookSink(cfg.webhook_url))
    return CompositeSink(sinks)

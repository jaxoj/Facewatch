"""Composable asynchronous alert dispatch."""

from __future__ import annotations

import logging
import queue
import threading

from vigil.alerts.sinks import build_sink
from vigil.config import AlertsConfig
from vigil.domain import Alert
from vigil.interfaces import AlertSink

log = logging.getLogger(__name__)


class AlertDispatcher:
    def __init__(self, sink: AlertSink, max_queue: int = 100):
        self._sink = sink
        self._q: queue.Queue[Alert | None] = queue.Queue(max_queue)
        self._thread = threading.Thread(target=self._run, name="alerts", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, alert: Alert) -> None:
        try:
            self._q.put_nowait(alert)
        except queue.Full:
            ident = alert.match.entry_id if alert.match else "perimeter"
            log.error("Alert queue full, dropping alert for %s", ident)

    def stop(self) -> None:
        try:
            self._q.put_nowait(None)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(None)
            except queue.Full:
                log.error("Unable to enqueue shutdown sentinel; worker may not stop")
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            log.warning(
                "Alert worker still alive after 5s; %d alerts lost",
                self._q.qsize(),
            )

    def _run(self) -> None:
        while (alert := self._q.get()) is not None:
            self._sink.send(alert)


def build_alert_sink(cfg: AlertsConfig) -> AlertSink:
    return build_sink(cfg)

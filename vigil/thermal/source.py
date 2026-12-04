"""Thermal camera source."""

from __future__ import annotations

import threading
import time

import cv2

from vigil.domain import Frame


class ThermalSource:
    """Capture a monochrome thermal stream with latest-frame semantics."""

    def __init__(self, camera_id: str, uri: str, stall_timeout_s: float = 10.0):
        self.camera_id = camera_id
        self._uri = int(uri) if str(uri).isdigit() else uri
        self._stall = stall_timeout_s
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._sequence = 0
        self._read_sequence = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name=f"thermal-{camera_id}"
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=5)

    def read(self, timeout: float = 1.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(
                lambda: self._sequence != self._read_sequence
                or self._stop.is_set(),
                timeout,
            )
            if self._sequence == self._read_sequence:
                return None
            self._read_sequence = self._sequence
            return self._latest

    def _loop(self) -> None:
        while not self._stop.is_set():
            capture = cv2.VideoCapture(self._uri)
            if not capture.isOpened():
                capture.release()
                if self._stop.wait(2.0):
                    break
                continue
            try:
                while not self._stop.is_set():
                    ok, image = capture.read()
                    if not ok:
                        break
                    with self._cond:
                        self._latest = Frame(self.camera_id, image, time.time())
                        self._sequence += 1
                        self._cond.notify_all()
            finally:
                capture.release()

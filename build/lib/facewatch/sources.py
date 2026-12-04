"""Camera frame sources with reconnect and latest-frame semantics.

A dedicated reader thread keeps only the newest frame, preventing inference
workers from accumulating a backlog of stale video frames.

Camera frame sources with reconnect and latest-frame semantics.
"""
from __future__ import annotations

import logging
import os
import threading
import time

import cv2

from facewatch.config import CameraConfig
from facewatch.domain import Frame

log = logging.getLogger(__name__)

_FFMPEG_OPTIONS = "rtsp_transport;tcp|timeout;5000000"
_FILE_SUFFIXES = (".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v", ".mpg", ".mpeg")


def _configure_ffmpeg() -> None:
    """Bound how long an RTSP read may block, and force TCP for corruption-free frames."""
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", _FFMPEG_OPTIONS)


class OpenCVStreamSource:
    def __init__(self, camera_id: str, uri: str,
                 reconnect_min_s: float = 1.0, reconnect_max_s: float = 30.0,
                 stall_timeout_s: float = 10.0):
        _configure_ffmpeg()
        self.camera_id = camera_id
        self._uri = int(uri) if str(uri).isdigit() else uri
        self._min, self._max = reconnect_min_s, reconnect_max_s
        self._stall = stall_timeout_s
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._seq = self._read_seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"src-{camera_id}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=5)

    def read(self, timeout: float = 1.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._read_seq or self._stop.is_set(), timeout)
            if self._seq == self._read_seq:
                return None
            self._read_seq = self._seq
            return self._latest

    def _loop(self) -> None:
        delay = self._min
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self._uri)
            if not cap.isOpened():
                cap.release()
                log.warning("[%s] cannot open stream, retrying in %.0fs", self.camera_id, delay)
                if self._stop.wait(delay):
                    break
                delay = min(delay * 2, self._max)
                continue
            log.info("[%s] stream connected", self.camera_id)
            delay = self._min
            self._read_until_error(cap)
            cap.release()

    def _read_until_error(self, cap) -> None:
        while not self._stop.is_set():
            if not self._safe_read(cap):
                if not self._stop.is_set():
                    log.warning("[%s] stream lost or stalled", self.camera_id)
                return

    def _safe_read(self, cap) -> bool:
        """Read one frame with a watchdog; returns False on error or stall."""
        ok, img = self._run_read(cap)
        if not ok:
            return False
        with self._cond:
            self._latest = Frame(self.camera_id, img, time.time())
            self._seq += 1
            self._cond.notify_all()
        return True

    def _run_read(self, cap) -> tuple[bool, object]:
        done = threading.Event()
        out = {"ok": False, "frame": None}

        def worker() -> None:
            try:
                out["ok"], out["frame"] = cap.read()
            except Exception:
                pass
            finally:
                done.set()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        if not done.wait(self._stall):
            log.warning("[%s] read stalled for %.1fs", self.camera_id, self._stall)
            return False, None
        return out["ok"], out["frame"]


class FileSource:
    """Sequential video-file reader for tests and offline regression runs."""

    def __init__(self, camera_id: str, path: str):
        self.camera_id = camera_id
        self._path = path
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self._cap = cv2.VideoCapture(self._path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {self._path}")

    def read(self, timeout: float = 1.0) -> Frame | None:
        with self._lock:
            if self._cap is None:
                return None
            ok, img = self._cap.read()
            if not ok:
                return None
            return Frame(self.camera_id, img, time.time())

    def stop(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


def create_source(cfg: CameraConfig):
    uri = str(cfg.uri)
    if uri.lower().endswith(_FILE_SUFFIXES):
        return FileSource(cfg.id, uri)
    return OpenCVStreamSource(cfg.id, uri)
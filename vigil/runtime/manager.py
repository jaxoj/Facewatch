"""Thread orchestration for camera pipelines, display, reload, and shutdown.

Inference is isolated per camera, watchlist reload runs separately, and OpenCV
display calls remain on the main thread through a snapshot board.
"""
from __future__ import annotations

import logging
import signal
import threading
import time
from dataclasses import dataclass

import cv2
from numpy.typing import NDArray

from vigil.alerts.dispatcher import AlertDispatcher
from vigil.face.pipeline import CameraPipeline
from vigil.interfaces import FrameSource, Matcher

log = logging.getLogger(__name__)

_ERROR_LOG_INTERVAL_S = 10.0
_STALE_FRAME_S = 5.0


@dataclass
class CameraRuntime:
    source: FrameSource
    pipeline: CameraPipeline


class CameraManager:
    def __init__(self, runtimes: list[CameraRuntime], dispatcher: AlertDispatcher,
                 matcher: Matcher, display: bool = True, reload_interval_s: float = 60.0,
                 voice_workers: list[tuple] | None = None,
                 thermal_workers: list[tuple] | None = None,
                 voice_matcher: Matcher | None = None,
                 correlator=None):
        self._runtimes = runtimes
        self.runtimes = runtimes
        self._dispatcher, self._matcher = dispatcher, matcher
        self._correlator = correlator
        self._voice_matcher = voice_matcher
        self._voice_workers = voice_workers or []
        self._thermal_workers = thermal_workers or []
        self.voice_workers = self._voice_workers
        self.thermal_workers = self._thermal_workers
        self._display, self._reload_s = display, reload_interval_s
        self._stop = threading.Event()
        self._stopped = False
        self._board: dict[str, NDArray] = {}
        self._last_ok: dict[str, float] = {}
        self._last_err_log: dict[str, float] = {}
        self._board_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._display_ok = display

    def run(self) -> None:
        self._install_signal_handlers()
        self._dispatcher.start()
        for source, pipeline in self._voice_workers:
            source.start()
            t = threading.Thread(
                target=self._voice_loop,
                args=(pipeline,),
                name=f"voice-{pipeline.checkpoint_id}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        for source, _pipeline in self._thermal_workers:
            source.start()
        for rt in self._runtimes:
            rt.source.start()
            t = threading.Thread(target=self._camera_loop, args=(rt,),
                                 name=f"cam-{rt.source.camera_id}", daemon=True)
            t.start()
            self._threads.append(t)
        for source, pipeline in self._thermal_workers:
            t = threading.Thread(
                target=self._thermal_loop,
                args=(source, pipeline),
                name=f"thermal-{source.camera_id}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        if self._reload_s > 0:
            threading.Thread(target=self._reload_loop, name="reload", daemon=True).start()
        try:
            self._main_loop()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._stop.set()
        for rt in self._runtimes:
            rt.source.stop()
        for source, _pipeline in self._voice_workers:
            source.stop()
        for source, _pipeline in self._thermal_workers:
            source.stop()
        for t in self._threads:
            t.join(timeout=5)
        self._dispatcher.stop()
        cv2.destroyAllWindows()
        log.info("Stopped")

    def _install_signal_handlers(self) -> None:
        def _on_term(*_) -> None:
            self._stop.set()
        try:
            signal.signal(signal.SIGTERM, _on_term)
        except (ValueError, OSError):
            log.debug("SIGTERM handler not installed (not main thread / unsupported)")

    def _camera_loop(self, rt: CameraRuntime) -> None:
        cam = rt.source.camera_id
        while not self._stop.is_set():
            frame = rt.source.read(timeout=1.0)
            if frame is None:
                continue
            try:
                out = rt.pipeline.process(frame)
            except Exception:
                now = time.monotonic()
                if now - self._last_err_log.get(cam, 0) >= _ERROR_LOG_INTERVAL_S:
                    log.exception("[%s] processing failed", cam)
                    self._last_err_log[cam] = now
                continue
            with self._board_lock:
                self._board[cam] = out
                self._last_ok[cam] = time.monotonic()

    def _voice_loop(self, pipeline) -> None:
        last_beat = time.monotonic()
        last_error = -_ERROR_LOG_INTERVAL_S
        while not self._stop.is_set():
            try:
                pipeline.tick()
            except Exception:
                now = time.monotonic()
                if now - last_error >= _ERROR_LOG_INTERVAL_S:
                    log.exception(
                        "[%s] voice processing failed", pipeline.checkpoint_id
                    )
                    last_error = now
            now = time.monotonic()
            if now - last_beat >= 10.0:
                log.info(
                    "[%s] voice heartbeat: %s",
                    pipeline.checkpoint_id,
                    pipeline.stats(),
                )
                last_beat = now
            self._stop.wait(0.01)

    def _thermal_loop(self, source, pipeline) -> None:
        while not self._stop.is_set():
            frame = source.read(timeout=1.0)
            if frame is None:
                continue
            try:
                out = pipeline.process(frame)
                with self._board_lock:
                    self._board[source.camera_id] = out
                    self._last_ok[source.camera_id] = time.monotonic()
            except Exception:
                log.exception("[%s] thermal processing failed", source.camera_id)

    def _reload_loop(self) -> None:
        while not self._stop.wait(self._reload_s):
            try:
                if self._matcher is not None:
                    self._matcher.reload()
                if self._voice_matcher is not None:
                    self._voice_matcher.reload()
            except Exception:
                log.exception("Watchlist reload failed")

    def _main_loop(self) -> None:
        while not self._stop.is_set():
            if self._display and self._display_ok:
                try:
                    self._draw_board()
                except cv2.error:
                    log.warning("Display unavailable, running headless")
                    self._display_ok = False
                    continue
                if cv2.waitKey(30) & 0xFF in (27, ord("q")):
                    return
            elif self._stop.wait(0.5):
                return

    def _draw_board(self) -> None:
        with self._board_lock:
            snapshot = dict(self._board)
            last = dict(self._last_ok)
        now = time.monotonic()
        for cam, img in snapshot.items():
            if now - last.get(cam, 0) > _STALE_FRAME_S:
                img = img.copy()
                cv2.putText(img, "NO SIGNAL", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.imshow(cam, img)
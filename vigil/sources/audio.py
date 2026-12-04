"""Microphone capture via `sounddevice`; latest-chunk semantics like FrameSource."""
from __future__ import annotations

import logging
import queue
import time

import numpy as np

from vigil.domain import AudioChunk

log = logging.getLogger(__name__)


class MicSource:
    def __init__(self, checkpoint_id: str, device: str,
                 sample_rate: int = 16000, block_ms: int = 500):
        self.checkpoint_id = checkpoint_id
        self._device = None if device in ("default", "") else (
            int(device) if device.isdigit() else device)
        self._sr = sample_rate
        self._block = int(sample_rate * block_ms / 1000)
        self._q: queue.Queue[AudioChunk] = queue.Queue(maxsize=4)
        self._stream = None

    def start(self) -> None:
        try:
            import sounddevice as sd
        except (ImportError, ModuleNotFoundError) as exc:
            raise ImportError(
                "Microphone capture requires the 'voice' extra "
                "(install sounddevice via vigil[voice])"
            ) from exc
        self._stream = sd.InputStream(
            device=self._device, channels=1, samplerate=self._sr,
            blocksize=self._block, dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        log.info("[%s] mic started @ %d Hz", self.checkpoint_id, self._sr)

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            log.debug("[%s] mic status: %s", self.checkpoint_id, status)
        pcm = np.asarray(indata[:, 0], np.float32).copy()
        chunk = AudioChunk(self.checkpoint_id, pcm, self._sr, time.time())
        try:
            self._q.put_nowait(chunk)
        except queue.Full:
            # keep newest: drop oldest
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(chunk)
            except queue.Full:
                pass

    def read(self, timeout: float = 1.0) -> AudioChunk | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
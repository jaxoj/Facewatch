"""Annotate alerts with cross-modal corroboration. Never suppresses."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from vigil.config import CheckpointConfig
from vigil.domain import Match, VoiceMatch


@dataclass(frozen=True, slots=True)
class Corroboration:
    """Cross-modal evidence seen within correlation_window_s of a primary alert."""

    entry_id: str
    score: float
    delta_s: float


class AlertCorrelator:
    def __init__(
        self,
        checkpoints: dict[str, CheckpointConfig],
        clock: Callable[[], float] = time.monotonic,
    ):
        self._window = {
            cp.id: cp.correlation_window_s for cp in checkpoints.values()
        }
        self._clock = clock
        self._lock = threading.Lock()
        self._faces: dict[str, deque] = {cp: deque() for cp in self._window}
        self._voices: dict[str, deque] = {cp: deque() for cp in self._window}
        self._last_frame: dict[str, np.ndarray] = {}

    def note_frame(self, camera_id: str, image: np.ndarray) -> None:
        with self._lock:
            self._last_frame[camera_id] = image

    def last_frame(self, camera_id: str) -> np.ndarray | None:
        with self._lock:
            return self._last_frame.get(camera_id)

    def note_face(
        self,
        checkpoint_id: str,
        match: Match,
        ts: float,
    ) -> Corroboration | None:
        return self._note(
            checkpoint_id,
            self._faces,
            self._voices,
            match.entry_id,
            match.score,
            ts,
        )

    def note_voice(
        self,
        checkpoint_id: str,
        match: VoiceMatch,
        ts: float,
    ) -> Corroboration | None:
        return self._note(
            checkpoint_id,
            self._voices,
            self._faces,
            match.entry_id,
            match.score,
            ts,
        )

    def _note(
        self,
        cp: str,
        own_q: dict,
        other_q: dict,
        entry_id: str,
        score: float,
        ts: float,
    ) -> Corroboration | None:
        window = self._window[cp]
        with self._lock:
            own = own_q[cp]
            other = other_q[cp]
            self._prune(own, ts, window)
            self._prune(other, ts, window)
            own.append((ts, entry_id, score))
            for other_ts, other_id, other_score in reversed(other):
                if other_id == entry_id:
                    return Corroboration(entry_id, other_score, ts - other_ts)
        return None

    @staticmethod
    def _prune(q: deque, now: float, window: float) -> None:
        while q and now - q[0][0] > window:
            q.popleft()

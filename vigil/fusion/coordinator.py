"""Combine face and voice evidence for a checkpoint into a single alert."""
from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

from vigil.config import CheckpointConfig
from vigil.domain import Alert, Match, VoiceMatch
from vigil.policy import Cooldown

Clock = Callable[[], float]


class DualBiometricCoordinator:
    def __init__(self, checkpoints: dict[str, CheckpointConfig],
                 cooldown: Cooldown, clock: Clock = time.monotonic):
        self._cfg = checkpoints
        self._cooldown = cooldown
        self._clock = clock
        self._lock = threading.Lock()
        self._faces: dict[str, deque] = {c: deque() for c in checkpoints}
        self._voices: dict[str, deque] = {c: deque() for c in checkpoints}
        self._publisher = None  # set by manager after construction

    def bind_publisher(self, publisher) -> None:
        self._publisher = publisher

    def _prune(self, q: deque, now: float, window: float) -> None:
        while q and now - q[0][0] > window:
            q.popleft()

    def register_face(self, checkpoint_id: str, match: Match,
                      frame_ctx: dict) -> None:
        """frame_ctx supplies (bbox, timestamp, image) so a dual alert can be built."""
        cfg = self._cfg[checkpoint_id]
        now = self._clock()
        with self._lock:
            q = self._faces[checkpoint_id]
            q.append((now, match, frame_ctx))
            self._prune(q, now, cfg.dual_window_s)
            self._prune(
                self._voices[checkpoint_id], now, cfg.dual_window_s
            )
            voice_hit = self._find_voice_locked(checkpoint_id, match.entry_id, now)
        if voice_hit is not None:
            self._fire_dual(checkpoint_id, match, voice_hit, frame_ctx)

    def register_voice(self, checkpoint_id: str, match: VoiceMatch,
                       timestamp: float) -> None:
        cfg = self._cfg[checkpoint_id]
        now = self._clock()
        with self._lock:
            q = self._voices[checkpoint_id]
            q.append((now, match))
            self._prune(q, now, cfg.dual_window_s)
            self._prune(
                self._faces[checkpoint_id], now, cfg.dual_window_s
            )
            face_hit = self._find_face_locked(checkpoint_id, match.entry_id, now)
        if face_hit is not None:
            _, face_match, ctx = face_hit
            self._fire_dual(checkpoint_id, face_match, match, ctx)

    def _find_voice_locked(self, cp: str, entry_id: str, now: float):
        for _timestamp, vm in reversed(self._voices[cp]):
            if vm.entry_id == entry_id:
                return vm
        return None

    def _find_face_locked(self, cp: str, entry_id: str, now: float):
        for item in reversed(self._faces[cp]):
            _, fm, ctx = item
            if fm.entry_id == entry_id:
                return item
        return None

    def _fire_dual(self, cp: str, face: Match, voice: VoiceMatch,
                   ctx: dict) -> None:
        if not self._cooldown.ready(f"dual:{cp}:{face.entry_id}"):
            return
        alert = Alert(
            camera_id=ctx["camera_id"], match=face, bbox=ctx["bbox"],
            timestamp=ctx["timestamp"], image=ctx["image"],
            kind="dual", voice_score=voice.score,
        )
        publisher = self._publisher
        if publisher is not None:
            publisher.submit(alert)

    def require_dual(self, checkpoint_id: str) -> bool:
        return self._cfg[checkpoint_id].require_dual
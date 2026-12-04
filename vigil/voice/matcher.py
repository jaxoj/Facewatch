"""Hot-reloadable voice matching; mirrors WatchlistMatcher."""
from __future__ import annotations

import logging
import threading

import numpy as np

from vigil.domain import VOICE_EMBEDDING_DIM, VoiceEmbedding, VoiceMatch
from vigil.interfaces import VoiceRepository
from vigil.storage.index import build_index

log = logging.getLogger(__name__)


class VoiceWatchlistMatcher:
    def __init__(self, repo: VoiceRepository, threshold: float,
                 index_kind: str = "auto", expected_model: str = ""):
        self._repo, self._threshold, self._kind = repo, threshold, index_kind
        self._expected = expected_model
        self._lock = threading.RLock()
        self._entries, self._index = [], None
        self.reload()

    def _ok(self, e) -> bool:
        if not self._expected or not e.model:
            return True
        if e.model != self._expected:
            log.warning(
                "Skipping voice entry %s (%s): enrolled with %r, "
                "configured model is %r",
                e.id,
                e.name,
                e.model,
                self._expected,
            )
            return False
        return True

    def reload(self) -> None:
        entries = [e for e in self._repo.list_all() if self._ok(e)]
        m = (np.stack([e.embedding for e in entries]) if entries
             else np.empty((0, VOICE_EMBEDDING_DIM), np.float32))
        idx = build_index(self._kind, m)
        with self._lock:
            self._entries, self._index = entries, idx
        log.info("Voice watchlist loaded: %d entries", len(entries))

    def match(self, emb: VoiceEmbedding) -> VoiceMatch | None:
        with self._lock:
            entries, idx = self._entries, self._index
        if idx is None or not entries:
            return None
        ids, scores = idx.search(emb.samples.reshape(1, -1))
        i, s = int(ids[0]), float(scores[0])
        if i < 0 or s < self._threshold:
            return None
        e = entries[i]
        return VoiceMatch(e.id, e.name, s)
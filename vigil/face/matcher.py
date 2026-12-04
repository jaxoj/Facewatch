"""Thread-safe, hot-reloadable matching against the enrolled face embeddings.

The repository is reloaded periodically to build a replacement vector index.
Camera threads receive an atomic entry/index pair so no one can observe a
partially updated watchlist.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Sequence

import numpy as np

from vigil.domain import EMBEDDING_DIM, Match
from vigil.interfaces import VectorIndex, WatchlistRepository
from vigil.storage.index import build_index

log = logging.getLogger(__name__)


class WatchlistMatcher:
    def __init__(self, repository: WatchlistRepository, threshold: float,
                 index_kind: str = "auto", expected_model: str = ""):
        self._repo = repository
        self._threshold = threshold
        self._kind = index_kind
        self._expected_model = expected_model
        self._lock = threading.RLock()
        self._entries: list = []
        self._index: VectorIndex | None = None
        self.reload()

    def _compatible(self, entry) -> bool:
        if not self._expected_model:
            return True
        if not entry.model:
            log.warning("Entry %s (%s) has no model tag; cannot verify compatibility",
                        entry.id, entry.name)
            return True
        if entry.model != self._expected_model:
            log.error("Skipping %s (%s): enrolled with %r, configured model is %r",
                      entry.id, entry.name, entry.model, self._expected_model)
            return False
        return True

    def reload(self) -> None:
        entries = [e for e in self._repo.list_all() if self._compatible(e)]
        matrix = (
            np.stack([e.embedding for e in entries])
            if entries else np.empty((0, EMBEDDING_DIM), np.float32)
        )
        index = build_index(self._kind, matrix)
        with self._lock:
            self._entries, self._index = entries, index
        log.info("Watchlist loaded: %d entries", len(entries))

    def match(self, embeddings: Sequence[np.ndarray]) -> list[Match | None]:
        if not len(embeddings):
            return []
        with self._lock:
            entries, index = self._entries, self._index
        if index is None:
            return [None] * len(embeddings)
        ids, scores = index.search(np.stack(embeddings))
        out: list[Match | None] = []
        for i, s in zip(ids, scores, strict=False):
            if i >= 0 and s >= self._threshold:
                e = entries[int(i)]
                out.append(Match(e.id, e.name, float(s)))
            else:
                out.append(None)
        return out
"""Create watchlist entries by averaging face embeddings from reference photos.

Each photo must contain at least one usable face.  The largest detected face is
used for that photo, and all selected embeddings are normalized as a group.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from vigil.domain import SCHEMA_VERSION, WatchlistEntry
from vigil.interfaces import FaceAnalyzer, WatchlistRepository

log = logging.getLogger(__name__)
_ENROLL_MIN_PAIRWISE_SIM = 0.4
_EPS = 1e-6


class EnrollmentError(RuntimeError):
    pass


class Enroller:
    def __init__(self, analyzer: FaceAnalyzer, repository: WatchlistRepository,
                 model_name: str = ""):
        self._analyzer = analyzer
        self._repo = repository
        self._model_name = model_name

    def enroll(self, entry_id: str, name: str, image_paths: list[str],
               meta: dict | None = None, force: bool = False) -> WatchlistEntry:
        if not force and self._repo.has(entry_id):
            raise EnrollmentError(
                f"Entry {entry_id!r} already exists; pass --force to overwrite")

        embeddings = []
        for path in image_paths:
            image = cv2.imread(path)
            if image is None:
                raise EnrollmentError(f"Cannot read image: {path}")
            faces = self._analyzer.analyze(image)
            if not faces:
                raise EnrollmentError(f"No usable face found in: {path}")
            if len(faces) > 1:
                log.warning("Multiple faces in %s (%d); using largest", path, len(faces))
            largest = max(faces, key=lambda f: f.bbox.area)
            embeddings.append(largest.embedding)

        if len(embeddings) >= 2:
            sims = [
                float(np.dot(embeddings[i], embeddings[j]))
                for i in range(len(embeddings))
                for j in range(i + 1, len(embeddings))
            ]
            mean_sim = float(np.mean(sims))
            if mean_sim < _ENROLL_MIN_PAIRWISE_SIM:
                log.warning("Enrollment images have low pairwise similarity (%.2f); "
                            "verify they show the same person clearly", mean_sim)

        mean = np.mean(embeddings, axis=0)
        norm = float(np.linalg.norm(mean))
        if norm < _EPS:
            raise EnrollmentError("Averaged embedding has zero norm; check input images")
        mean = (mean / norm).astype(np.float32)

        entry = WatchlistEntry(
            entry_id, name, mean, meta or {},
            model=self._model_name, schema_version=SCHEMA_VERSION,
        )
        self._repo.add(entry, force=force)
        return entry

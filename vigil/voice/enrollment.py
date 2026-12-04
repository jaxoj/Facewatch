"""Create voice watchlist entries by averaging voice embeddings."""

from __future__ import annotations

import logging

import numpy as np

from vigil.domain import SCHEMA_VERSION, VoiceWatchlistEntry
from vigil.face.enrollment import EnrollmentError
from vigil.interfaces import VoiceAnalyzer, VoiceRepository

log = logging.getLogger(__name__)

_MIN_PAIRWISE_SIM = 0.4
_EPS = 1e-6


def _load_wav(path: str) -> tuple[np.ndarray, int]:
    """Load a mono float32 WAV at its native sample rate. Lazy librosa import."""
    try:
        import librosa
    except ImportError as exc:
        raise EnrollmentError(
            "Voice enrollment requires the 'voice' extra "
            "(install librosa via vigil[voice])"
        ) from exc
    pcm, sample_rate = librosa.load(path, sr=None, mono=True)
    return pcm.astype(np.float32), int(sample_rate)


class VoiceEnroller:
    def __init__(
        self,
        analyzer: VoiceAnalyzer,
        repository: VoiceRepository,
        model_name: str = "",
    ):
        self._analyzer = analyzer
        self._repo = repository
        self._model_name = model_name

    def enroll(
        self,
        entry_id: str,
        name: str,
        wav_paths: list[str],
        meta: dict | None = None,
        force: bool = False,
    ) -> VoiceWatchlistEntry:
        if not force and self._repo.has(entry_id):
            raise EnrollmentError(
                f"Entry {entry_id!r} already exists; pass --force to overwrite"
            )

        embeddings = []
        for path in wav_paths:
            pcm, sample_rate = _load_wav(path)
            embedding = self._analyzer.embed(pcm, sample_rate)
            if embedding is None:
                raise EnrollmentError(
                    f"No usable speech found in: {path} "
                    "(silence, or shorter than min_duration_s)"
                )
            embeddings.append(embedding.samples)

        if len(embeddings) >= 2:
            similarities = [
                float(np.dot(embeddings[i], embeddings[j]))
                for i in range(len(embeddings))
                for j in range(i + 1, len(embeddings))
            ]
            mean_similarity = float(np.mean(similarities))
            if mean_similarity < _MIN_PAIRWISE_SIM:
                log.warning(
                    "Enrollment audio has low pairwise similarity (%.2f); "
                    "verify the clips are the same speaker on the same mic",
                    mean_similarity,
                )

        mean = np.mean(embeddings, axis=0)
        norm = float(np.linalg.norm(mean))
        if norm < _EPS:
            raise EnrollmentError(
                "Averaged voice embedding has zero norm; check input audio"
            )
        mean = (mean / norm).astype(np.float32)

        entry = VoiceWatchlistEntry(
            entry_id,
            name,
            mean,
            meta or {},
            model=self._model_name,
            schema_version=SCHEMA_VERSION,
        )
        self._repo.add(entry, force=force)
        return entry

"""Voice side of a checkpoint: capture, embed, match, and publish alerts."""
from __future__ import annotations

import logging

import numpy as np

from vigil.domain import Alert
from vigil.fusion.coordinator import AlertCorrelator
from vigil.interfaces import (
    AlertPublisher,
    AudioSource,
    VoiceAnalyzer,
    VoiceMatcher,
)
from vigil.policy import Cooldown

log = logging.getLogger(__name__)


class VoicePipeline:
    def __init__(
        self,
        checkpoint_id: str,
        camera_id: str,
        source: AudioSource,
        analyzer: VoiceAnalyzer,
        matcher: VoiceMatcher,
        publisher: AlertPublisher,
        correlator: AlertCorrelator | None = None,
        cooldown: Cooldown | None = None,
    ):
        self.checkpoint_id = checkpoint_id
        self._camera_id = camera_id
        self._src = source
        self._analyzer = analyzer
        self._matcher = matcher
        self._publisher = publisher
        self._correlator = correlator
        self._cooldown = cooldown
        self._chunks_seen = 0
        self._vad_rejected = 0
        self._below_threshold = 0
        self._suppressed = 0
        self._matches = 0
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_ts = 0.0

    def tick(self) -> None:
        while (chunk := self._src.read(timeout=0)) is not None:
            self._chunks_seen += 1
            if self._buffer.size == 0:
                self._buffer_start_ts = chunk.timestamp
            self._buffer = np.concatenate((self._buffer, chunk.samples))
            # Accumulate at least 1.5s of audio before embedding
            if len(self._buffer) < int(1.5 * chunk.sample_rate):
                continue
            buffer_duration = len(self._buffer) / chunk.sample_rate
            emb = self._analyzer.embed(self._buffer, chunk.sample_rate)
            self._buffer = np.zeros(0, dtype=np.float32)
            if emb is None:
                self._vad_rejected += 1
                log.debug(
                    "[%s] VAD rejected buffer (%.2fs)",
                    self.checkpoint_id,
                    buffer_duration,
                )
                continue
            match = self._matcher.match(emb)
            if match is None:
                self._below_threshold += 1
                log.debug(
                    "[%s] voice below threshold (emb %.2fs)",
                    self.checkpoint_id,
                    emb.duration_s,
                )
                continue
            if self._cooldown is not None and not self._cooldown.ready(match.entry_id):
                self._suppressed += 1
                log.debug(
                    "[%s] cooldown suppressed %s (%.1fs)",
                    self.checkpoint_id,
                    match.entry_id,
                    self._cooldown._seconds,
                )
                continue
            annotation = None
            if self._correlator is not None:
                annotation = self._correlator.note_voice(
                    self.checkpoint_id, match, self._buffer_start_ts
                )
            image = (
                self._correlator.last_frame(self._camera_id)
                if self._correlator is not None
                else None
            )
            self._matches += 1
            log.info(
                "[%s] VOICE MATCH %s '%s' score=%.3f",
                self.checkpoint_id,
                match.entry_id,
                match.name,
                match.score,
            )
            self._publisher.submit(
                Alert(
                    camera_id=self._camera_id,
                    match=match,
                    bbox=None,
                    timestamp=self._buffer_start_ts,
                    image=image,
                    kind="voice",
                    corroborating_score=(
                        annotation.score if annotation is not None else None
                    ),
                )
            )

    def stats(self) -> str:
        attempts = (
            self._vad_rejected + self._below_threshold + self._suppressed + self._matches
        )
        return (
            f"chunks_in={self._chunks_seen} attempts={attempts} "
            f"vad={self._vad_rejected} below={self._below_threshold} "
            f"suppressed={self._suppressed} matched={self._matches}"
        )

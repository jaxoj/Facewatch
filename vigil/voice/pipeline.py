"""Voice side of a checkpoint: capture, embed, match, and publish alerts."""
from __future__ import annotations

import logging

from vigil.domain import Alert
from vigil.fusion.coordinator import AlertCorrelator
from vigil.interfaces import (
    AlertPublisher,
    AudioSource,
    VoiceAnalyzer,
    VoiceMatcher,
)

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
    ):
        self.checkpoint_id = checkpoint_id
        self._camera_id = camera_id
        self._src = source
        self._analyzer = analyzer
        self._matcher = matcher
        self._publisher = publisher
        self._correlator = correlator

    def tick(self) -> None:
        while (chunk := self._src.read(timeout=0)) is not None:
            emb = self._analyzer.embed(chunk.samples, chunk.sample_rate)
            if emb is None:
                continue
            match = self._matcher.match(emb)
            if match is None:
                continue
            annotation = None
            if self._correlator is not None:
                annotation = self._correlator.note_voice(
                    self.checkpoint_id, match, chunk.timestamp
                )
            image = (
                self._correlator.last_frame(self._camera_id)
                if self._correlator is not None
                else None
            )
            self._publisher.submit(
                Alert(
                    camera_id=self._camera_id,
                    match=match,
                    bbox=None,
                    timestamp=chunk.timestamp,
                    image=image,
                    kind="voice",
                    corroborating_score=(
                        annotation.score if annotation is not None else None
                    ),
                )
            )
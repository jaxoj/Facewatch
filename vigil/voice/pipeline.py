"""Voice side of a checkpoint: capture → embed → match → register with coordinator."""
from __future__ import annotations

import logging

from vigil.fusion.coordinator import DualBiometricCoordinator
from vigil.interfaces import AudioSource, VoiceAnalyzer, VoiceMatcher

log = logging.getLogger(__name__)


class VoicePipeline:
    def __init__(self, checkpoint_id: str, source: AudioSource,
                 analyzer: VoiceAnalyzer, matcher: VoiceMatcher,
                 coordinator: DualBiometricCoordinator):
        self.checkpoint_id = checkpoint_id
        self._src = source
        self._analyzer = analyzer
        self._matcher = matcher
        self._coord = coordinator
    def tick(self) -> None:
        while (chunk := self._src.read(timeout=0)) is not None:
            emb = self._analyzer.embed(chunk.samples, chunk.sample_rate)
            if emb is None:
                continue
            match = self._matcher.match(emb)
            if match is None:
                continue
            self._coord.register_voice(
                self.checkpoint_id, match, chunk.timestamp
            )
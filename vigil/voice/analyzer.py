"""ECAPA-TDNN voice embedding extraction with energy-based VAD trimming."""
from __future__ import annotations

import logging
import threading
from typing import Any, cast

import numpy as np

from vigil.config import VoiceAnalyzerConfig
from vigil.domain import VOICE_EMBEDDING_DIM, VoiceEmbedding

log = logging.getLogger(__name__)


def _energy_db(pcm: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-12))
    return 20.0 * np.log10(rms + 1e-12)


def _trim_silence(pcm: np.ndarray, threshold_db: float) -> np.ndarray:
    """Keep the longest contiguous frame-level run above threshold."""
    frame = 320  # 20 ms @16 kHz
    n = len(pcm) // frame
    if n == 0:
        return pcm
    energies = np.array([_energy_db(pcm[i*frame:(i+1)*frame]) for i in range(n)])
    voice = np.where(energies >= threshold_db)[0]
    if voice.size == 0:
        return pcm[:0]
    start, end = int(voice[0]), int(voice[-1]) + 1
    return pcm[start*frame:end*frame]


class SpeechBrainVoiceAnalyzer:
    def __init__(self, cfg: VoiceAnalyzerConfig):
        from speechbrain.inference.speaker import EncoderClassifier  # heavy

        self._cfg = cfg
        self._enc = EncoderClassifier.from_hparams(
            source=cfg.model_name,
            savedir=cfg.model_dir,
            run_opts={"device": cfg.device},
        )
        self._lock = threading.Lock()  # single model, shared across checkpoints

    def embed(self, samples: np.ndarray, sample_rate: int) -> VoiceEmbedding | None:
        if sample_rate != self._cfg.sample_rate:
            samples = self._resample(samples, sample_rate, self._cfg.sample_rate)
        samples = _trim_silence(samples, self._cfg.vad_energy_db)
        duration = len(samples) / self._cfg.sample_rate
        if duration < self._cfg.min_duration_s:
            return None
        if duration > self._cfg.max_duration_s:
            samples = samples[-int(self._cfg.max_duration_s * self._cfg.sample_rate):]
            duration = self._cfg.max_duration_s

        with self._lock:
            try:
                import torch

                wav = torch.from_numpy(samples.astype(np.float32)).unsqueeze(0)
                result = cast(Any, self._enc.encode_batch(wav)).squeeze()
                emb = result.cpu().numpy() if hasattr(result, "cpu") else np.asarray(result)
            except ImportError:
                result = cast(Any, self._enc.encode_batch(
                    samples.astype(np.float32)[None, :]
                ))
                if hasattr(result, "detach"):
                    emb = result.detach().cpu().numpy()
                elif hasattr(result, "cpu"):
                    emb = result.cpu().numpy()
                else:
                    emb = np.asarray(result).squeeze()
        emb = np.asarray(emb, np.float32)
        if emb.shape != (VOICE_EMBEDDING_DIM,):
            log.error("Unexpected voice embedding shape %s", emb.shape)
            return None
        n = float(np.linalg.norm(emb))
        if n < 1e-6:
            return None
        return VoiceEmbedding((emb / n).astype(np.float32), duration, self._cfg.sample_rate)

    @staticmethod
    def _resample(pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
        if src == dst:
            return pcm
        try:
            import math

            from scipy.signal import resample_poly

            divisor = math.gcd(src, dst)
            result = resample_poly(
                pcm, up=dst // divisor, down=src // divisor
            )
            return np.asarray(result, dtype=np.float32)
        except ImportError:
            pass
        # SciPy unavailable: linear interpolation is retained as a documented fallback.
        n = int(round(len(pcm) * dst / src))
        idx = np.linspace(0, len(pcm) - 1, n)
        return np.interp(idx, np.arange(len(pcm)), pcm).astype(np.float32)
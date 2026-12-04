"""Plain immutable data types shared across every application layer.

This module has no I/O or heavy runtime dependencies.  It is the vocabulary
used by sources, analyzers, trackers, matchers, renderers, and alert sinks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

EMBEDDING_DIM = 512
VOICE_EMBEDDING_DIM = 192
SCHEMA_VERSION = 2


@dataclass(frozen=True, slots=True)
class BBox:
    """Clipped, axis-aligned face location with geometry and overlap helpers."""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def iou(self, other: BBox) -> float:
        iw = min(self.x2, other.x2) - max(self.x1, other.x1)
        ih = min(self.y2, other.y2) - max(self.y1, other.y1)
        if iw <= 0 or ih <= 0:
            return 0.0
        inter = iw * ih
        union = self.area + other.area - inter
        return inter / union if union else 0.0

    @classmethod
    def from_xyxy(cls, xyxy, width: int, height: int) -> BBox:
        x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy)
        return cls(max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2))


@dataclass(frozen=True, slots=True)
class Frame:
    camera_id: str
    image: np.ndarray
    timestamp: float


@dataclass(frozen=True, slots=True)
class Face:
    bbox: BBox
    embedding: np.ndarray  # L2-normalised, float32
    det_score: float


@dataclass(frozen=True, slots=True)
class WatchlistEntry:
    id: str
    name: str
    embedding: np.ndarray  # L2-normalised, float32
    meta: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class Match:
    entry_id: str
    name: str
    score: float


@dataclass(frozen=True, slots=True)
class Detection:
    """A face seen in one frame. `match` is set only once confirmed over time."""

    face: Face
    track_id: int
    candidate: Match | None  # raw single-frame match
    match: Match | None      # temporally confirmed match



@dataclass(frozen=True, slots=True)
class VoiceEmbedding:
    samples: np.ndarray          # L2-normalised float32, shape (192,)
    duration_s: float
    sample_rate: int

@dataclass(frozen=True, slots=True)
class VoiceWatchlistEntry:
    id: str
    name: str
    embedding: np.ndarray        # (192,) unit length
    meta: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    schema_version: int = SCHEMA_VERSION

@dataclass(frozen=True, slots=True)
class VoiceMatch:
    entry_id: str
    name: str
    score: float

@dataclass(frozen=True, slots=True)
class AudioChunk:
    checkpoint_id: str
    samples: np.ndarray          # float32 mono PCM, [-1, 1]
    sample_rate: int
    timestamp: float

@dataclass(frozen=True, slots=True)
class Polygon:
    """Axis-aligned to the frame, stored in normalized [0,1] coordinates."""
    points: tuple[tuple[float, float], ...]

    def contains(self, nx: float, ny: float) -> bool:
        # ray-casting; edges assumed simple polygon
        for index, (xi, yi) in enumerate(self.points):
            xj, yj = self.points[index - 1]
            cross = (nx - xi) * (yj - yi) - (ny - yi) * (xj - xi)
            dot = (nx - xi) * (nx - xj) + (ny - yi) * (ny - yj)
            if abs(cross) <= 1e-12 and dot <= 1e-12:
                return True
        inside = False
        n = len(self.points)
        j = n - 1
        for i in range(n):
            xi, yi = self.points[i]
            xj, yj = self.points[j]
            if (yi > ny) != (yj > ny):
                x_int = (xj - xi) * (ny - yi) / (yj - yi + 1e-12) + xi
                if nx < x_int:
                    inside = not inside
            j = i
        return inside

@dataclass(frozen=True, slots=True)
class GeofenceZone:
    id: str
    camera_id: str
    polygon: Polygon
    alert_when_inside: bool = True

@dataclass(frozen=True, slots=True)
class PersonDetection:
    """Thermal or generic body detection — no identity attached."""
    bbox: BBox
    track_id: int
    confidence: float

# --- Alert is extended but stays backwards-compatible ---
@dataclass(frozen=True, slots=True)
class Alert:
    camera_id: str
    match: Match | None              # None for perimeter alerts
    bbox: BBox
    timestamp: float
    image: np.ndarray
    kind: str = "match"              # "match" | "dual" | "perimeter"
    voice_score: float | None = None
    geofence_id: str | None = None
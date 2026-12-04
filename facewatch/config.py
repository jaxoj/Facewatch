"""Typed configuration loaded from YAML, validated once at startup."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(text: str) -> str:
    def repl(m: re.Match) -> str:
        name = m.group(1)
        value = os.environ.get(name)
        if value is None:
            raise ConfigError(f"Environment variable ${{{name}}} is not set")
        return value
    return _ENV_PATTERN.sub(repl, text)


def _build(cls, data: dict[str, Any] | None):
    data = data or {}
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"Invalid {cls.__name__}: {exc}") from exc


@dataclass
class AnalyzerConfig:
    model_name: str = "buffalo_l"
    det_size: tuple[int, int] = (640, 640)
    ctx_id: int = 0
    min_det_score: float = 0.6
    min_face_px: int = 40

    def __post_init__(self):
        self.det_size = (int(self.det_size[0]), int(self.det_size[1]))


@dataclass
class MatchingConfig:
    threshold: float = 0.45
    index: str = "auto"


@dataclass
class TrackingConfig:
    iou_threshold: float = 0.3
    max_age: int = 15


@dataclass
class ConfirmationConfig:
    window: int = 5
    min_hits: int = 3
    cooldown_s: float = 30.0


@dataclass
class WatchlistConfig:
    db_path: str = "data/watchlist.db"


@dataclass
class AlertsConfig:
    log: bool = True
    snapshot_dir: str | None = "data/alerts"
    webhook_url: str | None = None


@dataclass
class RenderConfig:
    show_labels: bool = True
    thickness: int = 2
    show_unmatched: bool = False


@dataclass
class CameraConfig:
    id: str
    uri: str
    process_every_n: int = 1
    enabled: bool = True


_SECTIONS = {
    "analyzer": AnalyzerConfig,
    "matching": MatchingConfig,
    "tracking": TrackingConfig,
    "confirmation": ConfirmationConfig,
    "watchlist": WatchlistConfig,
    "alerts": AlertsConfig,
    "render": RenderConfig,
}

_INDEX_KINDS = {"auto", "faiss", "numpy"}


@dataclass
class AppConfig:
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    confirmation: ConfirmationConfig = field(default_factory=ConfirmationConfig)
    watchlist: WatchlistConfig = field(default_factory=WatchlistConfig)
    alerts: AlertsConfig = field(default_factory=AlertsConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    cameras: list[CameraConfig] = field(default_factory=list)
    display: bool = True
    reload_interval_s: float = 60.0
    log_level: str = "INFO"

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "AppConfig":
        raw = dict(raw or {})
        allowed = {f.name for f in fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ConfigError(f"Unknown keys for AppConfig: {sorted(unknown)}")
        sections = {n: _build(k, raw.pop(n, None)) for n, k in _SECTIONS.items()}
        cameras = [_build(CameraConfig, c) for c in (raw.pop("cameras", None) or [])]
        try:
            cfg = cls(cameras=cameras, **sections, **raw)
        except TypeError as exc:
            raise ConfigError(str(exc)) from exc
        cfg.validate()
        return cfg

    def validate(self) -> None:
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ConfigError("Camera ids must be unique")
        c = self.confirmation
        if c.window < 1:
            raise ConfigError("confirmation.window must be >= 1")
        if c.min_hits < 1:
            raise ConfigError("confirmation.min_hits must be >= 1")
        if c.min_hits > c.window:
            raise ConfigError("confirmation.min_hits cannot exceed confirmation.window")
        if c.cooldown_s < 0:
            raise ConfigError("confirmation.cooldown_s must be >= 0")
        if not -1.0 <= self.matching.threshold <= 1.0:
            raise ConfigError("matching.threshold must be within [-1, 1]")
        if self.matching.index not in _INDEX_KINDS:
            raise ConfigError(f"matching.index must be one of {sorted(_INDEX_KINDS)}")
        if self.analyzer.min_det_score < 0 or self.analyzer.min_det_score > 1:
            raise ConfigError("analyzer.min_det_score must be within [0, 1]")
        if self.analyzer.min_face_px < 1:
            raise ConfigError("analyzer.min_face_px must be >= 1")
        if any(v <= 0 for v in self.analyzer.det_size):
            raise ConfigError("analyzer.det_size must be positive")
        if self.tracking.iou_threshold < 0 or self.tracking.iou_threshold > 1:
            raise ConfigError("tracking.iou_threshold must be within [0, 1]")
        if self.tracking.max_age < 0:
            raise ConfigError("tracking.max_age must be >= 0")
        if any(cam.process_every_n < 1 for cam in self.cameras):
            raise ConfigError("camera.process_every_n must be >= 1")
        if self.reload_interval_s < 0:
            raise ConfigError("reload_interval_s must be >= 0")
        if self.render.thickness < 1:
            raise ConfigError("render.thickness must be >= 1")


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        return AppConfig.from_dict({})
    text = _expand_env(Path(path).read_text())
    raw = yaml.safe_load(text)
    return AppConfig.from_dict(raw)
"""Typed configuration loaded from YAML, validated once at startup."""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)


class ConfigError(ValueError):
    pass


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(text: str, *, strict: bool = True) -> str:
    def repl(m: re.Match) -> str:
        name = m.group(1)
        value = os.environ.get(name)
        if value is None:
            if strict:
                raise ConfigError(f"Environment variable ${{{name}}} is not set")
            return ""
        return value
    return _ENV_PATTERN.sub(repl, text)


def _build(cls, data: dict[str, Any] | None):
    data = data or {}
    if cls is CheckpointConfig:
        data = dict(data)
        if "dual_window_s" in data:
            data["correlation_window_s"] = data.pop("dual_window_s")
            log.warning(
                "dual_window_s is deprecated; use correlation_window_s"
            )
        if "require_dual" in data:
            data.pop("require_dual")
            log.warning(
                "require_dual is deprecated and ignored; "
                "face alerts now fire independently"
            )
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
    enabled: bool = True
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


@dataclass
class VoiceAnalyzerConfig:
    model_name: str = "speechbrain/spkrec-ecapa-voxceleb"
    enabled: bool = True
    model_dir: str = "data/models/ecapa"
    device: str = "cpu"
    sample_rate: int = 16000
    min_duration_s: float = 1.0
    max_duration_s: float = 6.0
    vad_energy_db: float = -35.0

@dataclass
class VoiceMatchingConfig:
    threshold: float = 0.55
    index: str = "auto"

@dataclass
class VoiceWatchlistConfig:
    db_path: str = "data/watchlist.db"    # same DB, separate table

@dataclass
class CheckpointConfig:
    id: str
    camera_id: str              # must match a CameraConfig.id
    audio_device: str           # "0", "default", or ALSA/CoreAudio device name
    correlation_window_s: float = 6.0

@dataclass
class GeofenceConfig:
    zones: list[dict] = field(default_factory=list)
    # each: {id, camera_id, polygon: [[x,y],...], alert_when_inside: bool}

@dataclass
class ThermalConfig:
    enabled: bool = False
    input_index: int = 0               # thermal channel of the camera
    threshold_c: float = 30.0          # warm-body threshold (temp-encoded pixels)
    sensor_max_c: float = 40.0
    use_background_sub: bool = True
    min_blob_px: int = 400
    max_blob_px: int = 200_000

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
    voice_analyzer: VoiceAnalyzerConfig = field(default_factory=VoiceAnalyzerConfig)
    voice_matching: VoiceMatchingConfig = field(default_factory=VoiceMatchingConfig)
    voice_watchlist: VoiceWatchlistConfig = field(default_factory=VoiceWatchlistConfig)
    checkpoints: list[CheckpointConfig] = field(default_factory=list)
    geofencing: GeofenceConfig = field(default_factory=GeofenceConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    
    display: bool = True
    reload_interval_s: float = 60.0
    log_level: str = "INFO"
    
    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> AppConfig:
        raw = dict(raw or {})
        allowed = {f.name for f in fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ConfigError(f"Unknown keys for AppConfig: {sorted(unknown)}")
        sections = {n: _build(k, raw.pop(n, None)) for n, k in _SECTIONS.items()}
        cameras = [_build(CameraConfig, c) for c in (raw.pop("cameras", None) or [])]
        voice_analyzer = _build(
            VoiceAnalyzerConfig, raw.pop("voice_analyzer", None)
        )
        voice_matching = _build(
            VoiceMatchingConfig, raw.pop("voice_matching", None)
        )
        voice_watchlist = _build(
            VoiceWatchlistConfig, raw.pop("voice_watchlist", None)
        )
        checkpoints = [
            _build(CheckpointConfig, checkpoint)
            for checkpoint in (raw.pop("checkpoints", None) or [])
        ]
        geofencing = _build(GeofenceConfig, raw.pop("geofencing", None))
        thermal = _build(ThermalConfig, raw.pop("thermal", None))
        try:
            cfg = cls(
                cameras=cameras,
                voice_analyzer=voice_analyzer,
                voice_matching=voice_matching,
                voice_watchlist=voice_watchlist,
                checkpoints=checkpoints,
                geofencing=geofencing,
                thermal=thermal,
                **sections,
                **raw,
            )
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
        cam_ids = {c.id for c in self.cameras}
        for cp in self.checkpoints:
            if cp.camera_id not in cam_ids:
                raise ConfigError(
                    f"checkpoint {cp.id!r} refers to unknown camera {cp.camera_id!r}")
            if cp.correlation_window_s <= 0:
                raise ConfigError(
                    "checkpoint.correlation_window_s must be > 0"
                )
        for z in self.geofencing.zones:
            if len(z.get("polygon", [])) < 3:
                raise ConfigError(f"geofence {z.get('id')!r} needs ≥3 vertices")
            if z.get("camera_id") not in cam_ids:
                raise ConfigError(f"geofence {z.get('id')!r} refers to unknown camera")
        if not 0.0 <= self.voice_matching.threshold <= 1.0:
            raise ConfigError("voice_matching.threshold must be within [0,1]")
        if self.thermal.min_blob_px >= self.thermal.max_blob_px:
            raise ConfigError("thermal.min_blob_px must be < thermal.max_blob_px")
        if not (
            self.analyzer.enabled
            or self.voice_analyzer.enabled
            or self.thermal.enabled
        ):
            raise ConfigError("At least one subsystem must be enabled")
        if self.voice_analyzer.enabled and not self.checkpoints:
            log.warning(
                "voice is enabled but no checkpoints are configured; "
                "voice will not run"
            )
        checkpoint_cameras = {cp.camera_id for cp in self.checkpoints}
        if self.thermal.enabled and not any(
            camera.id not in checkpoint_cameras for camera in self.cameras
        ):
            log.warning(
                "thermal is enabled but no cameras are eligible "
                "for thermal processing"
            )


def load_config(
    path: str | Path | None = None, *, strict: bool = True
) -> AppConfig:
    if path is None:
        return AppConfig.from_dict({})
    text = _expand_env(Path(path).read_text(), strict=strict)
    raw = yaml.safe_load(text)
    if not strict and isinstance(raw, dict):
        watchlist = raw.get("watchlist")
        if isinstance(watchlist, dict) and watchlist.get("db_path") is None:
            raise ConfigError("Environment variable for watchlist.db_path is not set")
    return AppConfig.from_dict(raw)


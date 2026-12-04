"""Composition root: the only module that wires concrete implementations together.

The rest of the application depends mainly on protocols.  Keeping construction
here makes those protocols real boundaries rather than distributed imports.
"""
from __future__ import annotations

from vigil.alerts.dispatcher import AlertDispatcher
from vigil.alerts.sinks import build_sink
from vigil.config import AppConfig
from vigil.face.analyzer import InsightFaceAnalyzer
from vigil.face.matcher import WatchlistMatcher
from vigil.face.pipeline import CameraPipeline
from vigil.face.renderer import RedBoxRenderer
from vigil.face.tracking import IoUTracker
from vigil.fusion.coordinator import AlertCorrelator
from vigil.geofence import GeofencePolicy
from vigil.policy import ConfirmationPolicy, Cooldown
from vigil.runtime.manager import CameraManager, CameraRuntime
from vigil.sources.audio import MicSource
from vigil.sources.camera import create_source
from vigil.storage.sqlite import SQLiteVoiceRepository, SQLiteWatchlistRepository
from vigil.thermal.detector import BlobPersonDetector
from vigil.thermal.pipeline import ThermalPipeline
from vigil.thermal.source import ThermalSource
from vigil.voice.analyzer import SpeechBrainVoiceAnalyzer
from vigil.voice.matcher import VoiceWatchlistMatcher
from vigil.voice.pipeline import VoicePipeline


def build_repository(cfg: AppConfig) -> SQLiteWatchlistRepository:
    return SQLiteWatchlistRepository(cfg.watchlist.db_path)

def build_manager(cfg: AppConfig) -> CameraManager:
    cameras = [c for c in cfg.cameras if c.enabled]
    face_repo = None
    face_matcher = None
    if cfg.analyzer.enabled:
        face_repo = SQLiteWatchlistRepository(cfg.watchlist.db_path)
        face_matcher = WatchlistMatcher(
            face_repo,
            cfg.matching.threshold,
            cfg.matching.index,
            expected_model=cfg.analyzer.model_name,
        )

    # --- Voice stack, only if checkpoints are configured ---
    checkpoints = {cp.id: cp for cp in cfg.checkpoints}
    voice_matcher = None
    voice_analyzer = None
    correlator = None
    if cfg.voice_analyzer.enabled and checkpoints:
        voice_repo = SQLiteVoiceRepository(cfg.voice_watchlist.db_path)
        voice_matcher = VoiceWatchlistMatcher(
            voice_repo, cfg.voice_matching.threshold, cfg.voice_matching.index,
            expected_model=cfg.voice_analyzer.model_name)
        voice_analyzer = SpeechBrainVoiceAnalyzer(cfg.voice_analyzer)
    if (
        cfg.analyzer.enabled
        and cfg.voice_analyzer.enabled
        and checkpoints
    ):
        correlator = AlertCorrelator(checkpoints)

    # --- Geofencing ---
    geofence = GeofencePolicy(cfg.geofencing) if cfg.geofencing.zones else None

    analyzer = InsightFaceAnalyzer(cfg.analyzer) if cfg.analyzer.enabled else None
    dispatcher = AlertDispatcher(build_sink(cfg.alerts))
    renderer = RedBoxRenderer(cfg.render.show_labels, cfg.render.thickness,
                              cfg.render.show_unmatched)
    policy = ConfirmationPolicy(cfg.confirmation.min_hits)

    cam_to_checkpoint = {cp.camera_id: cp.id for cp in cfg.checkpoints}

    # --- Camera runtimes ---
    runtimes, voice_workers, thermal_workers = [], [], []
    for cam in cameras:
        if cfg.thermal.enabled and cam.id not in cam_to_checkpoint:
            # thermal perimeter camera
            tp = ThermalPipeline(
                cam.id, BlobPersonDetector(cfg.thermal),
                IoUTracker(cfg.tracking.iou_threshold, cfg.tracking.max_age,
                           cfg.confirmation.window),
                geofence, Cooldown(cfg.confirmation.cooldown_s),
                dispatcher, cam.process_every_n)
            thermal_workers.append((ThermalSource(cam.id, cam.uri), tp))
            continue

        if cfg.analyzer.enabled:
            pipeline = CameraPipeline(
                camera_id=cam.id, analyzer=analyzer, matcher=face_matcher,
                tracker=IoUTracker(cfg.tracking.iou_threshold, cfg.tracking.max_age,
                                   cfg.confirmation.window),
                policy=policy, cooldown=Cooldown(cfg.confirmation.cooldown_s),
                publisher=dispatcher, renderer=renderer,
                process_every_n=cam.process_every_n,
                geofence=geofence, correlator=correlator,
                checkpoint_id=cam_to_checkpoint.get(cam.id),
            )
            runtimes.append(CameraRuntime(create_source(cam), pipeline))

    if cfg.voice_analyzer.enabled and checkpoints:
        for cp in cfg.checkpoints:
            mic = MicSource(
                cp.id,
                cp.audio_device,
                sample_rate=cfg.voice_analyzer.sample_rate,
            )
            pipeline = VoicePipeline(
                cp.id,
                cp.camera_id,
                mic,
                voice_analyzer,
                voice_matcher,
                dispatcher,
                correlator,
                Cooldown(cfg.confirmation.cooldown_s),
            )
            voice_workers.append((
                mic,
                pipeline,
            ))

    if not runtimes and not voice_workers and not thermal_workers:
        raise ValueError(
            "No subsystems are running; check your config and CLI flags"
        )

    return CameraManager(runtimes, dispatcher, face_matcher, cfg.display,
                         cfg.reload_interval_s,
                         voice_workers=voice_workers,
                         thermal_workers=thermal_workers,
                         voice_matcher=voice_matcher,
                         correlator=correlator)

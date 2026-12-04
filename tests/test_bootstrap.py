from vigil.config import AppConfig


class DummySource:
    def __init__(self, camera_id, uri):
        self.camera_id = camera_id

    def start(self):
        pass

    def stop(self):
        pass

    def read(self, timeout=1.0):
        return None


class DummyFaceMatcher:
    def __init__(self, *args, **kwargs):
        pass

    def reload(self):
        pass


class DummyAnalyzer:
    def __init__(self, *args, **kwargs):
        pass


class DummyRepository:
    def __init__(self, *args, **kwargs):
        pass

    def list_all(self):
        return []


class DummyManager:
    def __init__(
        self,
        runtimes,
        dispatcher,
        matcher,
        display=True,
        reload_interval_s=60.0,
        voice_workers=None,
        thermal_workers=None,
        voice_matcher=None,
    ):
        self.runtimes = runtimes
        self.dispatcher = dispatcher
        self.matcher = matcher
        self.display = display
        self.reload_interval_s = reload_interval_s
        self.voice_workers = voice_workers or []
        self.thermal_workers = thermal_workers or []
        self.voice_matcher = voice_matcher


def _patch_common(monkeypatch):
    import vigil.bootstrap as bootstrap

    monkeypatch.setattr(bootstrap, "CameraManager", DummyManager)
    monkeypatch.setattr(bootstrap, "CameraRuntime", lambda source, pipeline: (source, pipeline))
    monkeypatch.setattr(bootstrap, "create_source", lambda cfg: DummySource(cfg.id, cfg.uri))
    monkeypatch.setattr(bootstrap, "SQLiteWatchlistRepository", DummyRepository)
    monkeypatch.setattr(bootstrap, "WatchlistMatcher", DummyFaceMatcher)
    monkeypatch.setattr(bootstrap, "InsightFaceAnalyzer", DummyAnalyzer)
    monkeypatch.setattr(bootstrap, "RedBoxRenderer", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "ConfirmationPolicy", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "Cooldown", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "AlertDispatcher", lambda sink: sink)
    monkeypatch.setattr(bootstrap, "build_sink", lambda alerts: object())
    monkeypatch.setattr(bootstrap, "IoUTracker", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        bootstrap,
        "CameraPipeline",
        lambda **kwargs: object(),
    )


def test_build_manager_without_checkpoints_matches_legacy_signature(monkeypatch):
    _patch_common(monkeypatch)
    cfg = AppConfig.from_dict(
        {
            "cameras": [{"id": "cam", "uri": "test.mp4"}],
            "display": False,
            "reload_interval_s": 30,
        }
    )

    import vigil.bootstrap as bootstrap

    manager = bootstrap.build_manager(cfg)
    assert manager.display is False
    assert manager.reload_interval_s == 30
    assert manager.voice_workers == []
    assert manager.thermal_workers == []
    assert manager.voice_matcher is None


def test_build_manager_wires_coordinator_publisher(monkeypatch):
    _patch_common(monkeypatch)
    import vigil.bootstrap as bootstrap

    coordinator_instances = []

    class DummyDispatcher:
        def __init__(self, sink):
            self.sink = sink

    class DummyCoordinator:
        def __init__(self, checkpoints, cooldown):
            coordinator_instances.append(self)
            self._publisher = None

        def bind_publisher(self, publisher):
            self._publisher = publisher

        def require_dual(self, checkpoint_id):
            return True

    class DummyVoiceRepo(DummyRepository):
        pass

    class DummyVoiceMatcher(DummyFaceMatcher):
        pass

    class DummyVoiceAnalyzer:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(bootstrap, "AlertDispatcher", DummyDispatcher)
    monkeypatch.setattr(bootstrap, "DualBiometricCoordinator", DummyCoordinator)
    monkeypatch.setattr(bootstrap, "SQLiteVoiceRepository", DummyVoiceRepo)
    monkeypatch.setattr(bootstrap, "VoiceWatchlistMatcher", DummyVoiceMatcher)
    monkeypatch.setattr(bootstrap, "SpeechBrainVoiceAnalyzer", DummyVoiceAnalyzer)
    monkeypatch.setattr(bootstrap, "MicSource", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "VoicePipeline", lambda *args, **kwargs: object())

    cfg = AppConfig.from_dict(
        {
            "cameras": [{"id": "cam", "uri": "test.mp4"}],
            "checkpoints": [{
                "id": "cp",
                "camera_id": "cam",
                "audio_device": "default",
            }],
        }
    )
    manager = bootstrap.build_manager(cfg)
    coordinator = coordinator_instances[0]
    assert coordinator._publisher is manager.dispatcher


def test_build_manager_mic_source_constructed_before_pipeline(monkeypatch):
    _patch_common(monkeypatch)
    import vigil.bootstrap as bootstrap

    instances = []

    class DummyCoordinator:
        def __init__(self, checkpoints, cooldown):
            pass

        def bind_publisher(self, publisher):
            pass

        def require_dual(self, checkpoint_id):
            return True

    class DummyMic:
        def __init__(self, *args, **kwargs):
            instances.append(self)

    monkeypatch.setattr(bootstrap, "DualBiometricCoordinator", DummyCoordinator)
    monkeypatch.setattr(bootstrap, "SQLiteVoiceRepository", DummyRepository)
    monkeypatch.setattr(bootstrap, "VoiceWatchlistMatcher", DummyFaceMatcher)
    monkeypatch.setattr(bootstrap, "SpeechBrainVoiceAnalyzer", DummyAnalyzer)
    monkeypatch.setattr(bootstrap, "MicSource", DummyMic)
    monkeypatch.setattr(
        bootstrap,
        "VoicePipeline",
        lambda checkpoint_id, source, *args: (
            instances.append(("pipeline", source)) or object()
        ),
    )

    cfg = AppConfig.from_dict(
        {
            "cameras": [{"id": "cam", "uri": "test.mp4"}],
            "checkpoints": [{
                "id": "cp",
                "camera_id": "cam",
                "audio_device": "default",
            }],
        }
    )
    bootstrap.build_manager(cfg)
    mic = instances[0]
    pipeline_source = instances[1][1]
    assert isinstance(mic, DummyMic)
    assert pipeline_source is mic


from vigil.config import AppConfig


class DummyManager:
    def __init__(self, correlator=None, runtimes=None, voice_workers=None,
                 thermal_workers=None):
        self._correlator = correlator
        self.runtimes = runtimes or []
        self.voice_workers = voice_workers or []
        self.thermal_workers = thermal_workers or []

    def run(self):
        pass


def test_face_only_mode_skips_voice_model_load(monkeypatch):
    import vigil.bootstrap as bootstrap

    class VoiceBoom:
        def __init__(self, *args, **kwargs):
            raise AssertionError("voice model should not load")

    class MicBoom:
        def __init__(self, *args, **kwargs):
            raise AssertionError("mic should not open")

    monkeypatch.setattr(bootstrap, "SpeechBrainVoiceAnalyzer", VoiceBoom)
    monkeypatch.setattr(bootstrap, "MicSource", MicBoom)
    monkeypatch.setattr(bootstrap, "InsightFaceAnalyzer", lambda cfg: object())
    monkeypatch.setattr(bootstrap, "SQLiteWatchlistRepository", lambda path: object())
    monkeypatch.setattr(bootstrap, "WatchlistMatcher", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "CameraPipeline", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "CameraRuntime", lambda source, pipeline: (source, pipeline))
    monkeypatch.setattr(bootstrap, "create_source", lambda cfg: object())
    monkeypatch.setattr(bootstrap, "RedBoxRenderer", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "ConfirmationPolicy", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "Cooldown", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "IoUTracker", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "AlertDispatcher", lambda sink: object())
    monkeypatch.setattr(bootstrap, "build_sink", lambda cfg: object())
    cfg = AppConfig.from_dict({
        "analyzer": {"enabled": True},
        "voice_analyzer": {"enabled": False},
        "thermal": {"enabled": False},
        "cameras": [{"id": "cam", "uri": "test"}],
    })
    manager = bootstrap.build_manager(cfg)
    assert manager._correlator is None
    assert manager.voice_workers == []


def test_voice_only_mode_skips_face_model_load(monkeypatch):
    import vigil.bootstrap as bootstrap

    class FaceBoom:
        def __init__(self, *args, **kwargs):
            raise AssertionError("face model should not load")

    class DummyVoiceAnalyzer:
        def __init__(self, *args, **kwargs):
            pass

    class DummyMic:
        checkpoint_id = "cp"

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(bootstrap, "InsightFaceAnalyzer", FaceBoom)
    monkeypatch.setattr(bootstrap, "SpeechBrainVoiceAnalyzer", DummyVoiceAnalyzer)
    monkeypatch.setattr(bootstrap, "MicSource", DummyMic)
    monkeypatch.setattr(bootstrap, "SQLiteVoiceRepository", lambda path: object())
    monkeypatch.setattr(bootstrap, "VoiceWatchlistMatcher", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "VoicePipeline", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "AlertDispatcher", lambda sink: object())
    monkeypatch.setattr(bootstrap, "build_sink", lambda cfg: object())
    cfg = AppConfig.from_dict({
        "analyzer": {"enabled": False},
        "voice_analyzer": {"enabled": True},
        "thermal": {"enabled": False},
        "cameras": [{"id": "cam", "uri": "test"}],
        "checkpoints": [{
            "id": "cp",
            "camera_id": "cam",
            "audio_device": "default",
        }],
    })
    manager = bootstrap.build_manager(cfg)
    assert manager._correlator is None
    assert manager.runtimes == []
    assert len(manager.voice_workers) == 1


def test_both_mode_constructs_correlator(monkeypatch):
    import vigil.bootstrap as bootstrap

    monkeypatch.setattr(bootstrap, "InsightFaceAnalyzer", lambda cfg: object())
    monkeypatch.setattr(bootstrap, "SQLiteWatchlistRepository", lambda path: object())
    monkeypatch.setattr(bootstrap, "WatchlistMatcher", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "SQLiteVoiceRepository", lambda path: object())
    monkeypatch.setattr(bootstrap, "VoiceWatchlistMatcher", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "SpeechBrainVoiceAnalyzer", lambda cfg: object())
    monkeypatch.setattr(bootstrap, "MicSource", lambda *args, **kwargs: type("Mic", (), {
        "checkpoint_id": "cp",
        "start": lambda self: None,
        "stop": lambda self: None,
    })())
    monkeypatch.setattr(bootstrap, "VoicePipeline", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "CameraPipeline", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "CameraRuntime", lambda source, pipeline: (source, pipeline))
    monkeypatch.setattr(bootstrap, "create_source", lambda cfg: object())
    monkeypatch.setattr(bootstrap, "RedBoxRenderer", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "ConfirmationPolicy", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "Cooldown", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "IoUTracker", lambda *args, **kwargs: object())
    monkeypatch.setattr(bootstrap, "AlertDispatcher", lambda sink: object())
    monkeypatch.setattr(bootstrap, "build_sink", lambda cfg: object())

    cfg = AppConfig.from_dict({
        "analyzer": {"enabled": True},
        "voice_analyzer": {"enabled": True},
        "thermal": {"enabled": False},
        "cameras": [{"id": "cam", "uri": "test"}],
        "checkpoints": [{
            "id": "cp",
            "camera_id": "cam",
            "audio_device": "default",
        }],
    })
    manager = bootstrap.build_manager(cfg)
    assert hasattr(manager, "_correlator")
    assert manager._correlator is not None


def test_cli_flag_overrides_config(tmp_path, monkeypatch):
    import vigil.bootstrap as bootstrap
    import vigil.cli as cli

    constructed = []
    monkeypatch.setattr(
        bootstrap,
        "build_manager",
        lambda cfg: (
            constructed.append(cfg.voice_analyzer.enabled)
            or DummyManager()
        ),
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "voice_analyzer:\n"
        "  enabled: true\n"
    )
    assert cli.main(["--config", str(cfg), "run", "--no-voice"]) == 0
    assert constructed == [False]


def test_cli_flag_can_enable_disabled_subsystem(tmp_path, monkeypatch):
    import vigil.bootstrap as bootstrap
    import vigil.cli as cli

    constructed = []
    monkeypatch.setattr(
        bootstrap,
        "build_manager",
        lambda cfg: (
            constructed.append(cfg.voice_analyzer.enabled)
            or DummyManager()
        ),
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "voice_analyzer:\n"
        "  enabled: false\n"
    )
    assert cli.main(["--config", str(cfg), "run", "--voice"]) == 0
    assert constructed == [True]


def test_no_subsystems_enabled_raises(tmp_path, capsys):
    import vigil.cli as cli

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "cameras:\n"
        "  - id: cam\n"
        "    uri: test\n"
    )
    rc = cli.main([
        "--config", str(cfg), "run",
        "--no-face", "--no-voice", "--no-thermal",
    ])
    assert rc == 1
    assert "No subsystems are running" in capsys.readouterr().err

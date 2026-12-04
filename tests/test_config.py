import pytest

from vigil.config import AppConfig, ConfigError, load_config


def test_env_substitution(monkeypatch, tmp_path):
    monkeypatch.setenv("FW_DB", "/tmp/fw.db")
    p = tmp_path / "c.yaml"
    p.write_text("watchlist:\n  db_path: ${FW_DB}\n")
    cfg = load_config(p)
    assert cfg.watchlist.db_path == "/tmp/fw.db"


def test_missing_env_var(monkeypatch, tmp_path):
    monkeypatch.delenv("FW_MISSING", raising=False)
    p = tmp_path / "c.yaml"
    p.write_text("watchlist:\n  db_path: ${FW_MISSING}\n")
    with pytest.raises(ConfigError, match="FW_MISSING"):
        load_config(p)


@pytest.mark.parametrize("payload", [
    {"confirmation": {"cooldown_s": -5}},
    {"confirmation": {"window": 0}},
    {"confirmation": {"min_hits": 0}},
    {"confirmation": {"window": 2, "min_hits": 5}},
    {"matching": {"threshold": 2.0}},
    {"matching": {"index": "bogus"}},
    {"analyzer": {"det_size": [0, 0]}},
    {"analyzer": {"min_det_score": -0.1}},
    {"tracking": {"iou_threshold": 1.5}},
    {"tracking": {"max_age": -1}},
    {"render": {"thickness": 0}},
    {"cameras": [{"id": "a", "uri": "x", "process_every_n": 0}]},
])
def test_invalid_values_rejected(payload):
    with pytest.raises(ConfigError):
        AppConfig.from_dict(payload)


def test_missing_camera_id_is_config_error():
    with pytest.raises(ConfigError):
        AppConfig.from_dict({"cameras": [{"uri": "rtsp://x"}]})


def test_unknown_top_level_key():
    with pytest.raises(ConfigError, match="Unknown keys"):
        AppConfig.from_dict({"bogus": 1})


def test_render_defaults():
    cfg = AppConfig.from_dict({})
    assert cfg.render.show_labels is True
    assert cfg.render.thickness == 2
    assert cfg.render.show_unmatched is False


def test_require_dual_is_accepted_but_ignored():
    cfg = AppConfig.from_dict({
        "checkpoints": [{
            "id": "cp",
            "camera_id": "cam",
            "audio_device": "default",
            "require_dual": True,
        }],
        "cameras": [{"id": "cam", "uri": "test"}],
    })
    assert not hasattr(cfg.checkpoints[0], "require_dual")


def test_dual_window_s_maps_to_correlation_window_s():
    cfg = AppConfig.from_dict({
        "checkpoints": [{
            "id": "cp",
            "camera_id": "cam",
            "audio_device": "default",
            "dual_window_s": 9,
        }],
        "cameras": [{"id": "cam", "uri": "test"}],
    })
    assert cfg.checkpoints[0].correlation_window_s == 9


def test_all_subsystems_disabled_raises():
    with pytest.raises(ConfigError, match="At least one subsystem"):
        AppConfig.from_dict({
            "analyzer": {"enabled": False},
            "voice_analyzer": {"enabled": False},
            "thermal": {"enabled": False},
        })


def test_voice_enabled_without_checkpoints_warns(caplog):
    with caplog.at_level("WARNING"):
        AppConfig.from_dict({"voice_analyzer": {"enabled": True}})
    assert "voice will not run" in caplog.text


def test_thermal_enabled_without_thermal_cameras_warns(caplog):
    with caplog.at_level("WARNING"):
        AppConfig.from_dict({
            "thermal": {"enabled": True},
            "cameras": [{"id": "cam", "uri": "test"}],
            "checkpoints": [{
                "id": "cp",
                "camera_id": "cam",
                "audio_device": "default",
            }],
        })
    assert "no cameras are eligible" in caplog.text
import pytest

from facewatch.config import AppConfig, ConfigError, load_config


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
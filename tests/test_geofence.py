import pytest

from vigil.config import AppConfig, ConfigError, GeofenceConfig
from vigil.domain import BBox
from vigil.geofence import GeofencePolicy, _foot_point

SQUARE = {
    "id": "zone",
    "camera_id": "cam",
    "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
}


@pytest.mark.parametrize(
    ("point", "expected"),
    [((0.5, 0.5), True), ((1.0, 1.0), False), ((0.1, 0.5), True)],
)
def test_polygon_contains(point, expected):
    policy = GeofencePolicy(GeofenceConfig(zones=[SQUARE]))
    zone = policy.zones_for("cam")[0]
    assert zone.polygon.contains(*point) is expected


def test_foot_point_uses_bottom_center():
    assert _foot_point(BBox(10, 10, 30, 50), 100, 100) == (0.2, 0.5)


def test_restricted_and_exclusion_semantics():
    inside = GeofencePolicy(GeofenceConfig(zones=[SQUARE]))
    assert inside.trigger_zone("cam", BBox(40, 40, 60, 60), 100, 100) is not None
    outside = dict(SQUARE, alert_when_inside=False)
    policy = GeofencePolicy(GeofenceConfig(zones=[outside]))
    assert policy.trigger_zone("cam", BBox(90, 90, 95, 95), 100, 100) is not None


def test_zone_with_two_points_rejected():
    with pytest.raises(ConfigError):
        AppConfig.from_dict({
            "cameras": [{"id": "cam", "uri": "x"}],
            "geofencing": {"zones": [{
                "id": "bad", "camera_id": "cam", "polygon": [[0, 0], [1, 1]]
            }]},
        })

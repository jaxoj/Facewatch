"""Polygon-based ROI gate: alert only when the subject is inside (or outside) a zone."""
from __future__ import annotations

import logging

from vigil.config import GeofenceConfig
from vigil.domain import BBox, GeofenceZone, Polygon

log = logging.getLogger(__name__)


def _foot_point(bbox: BBox, w: int, h: int) -> tuple[float, float]:
    """Normalized bottom-center of the bbox — the ground contact point."""
    cx = (bbox.x1 + bbox.x2) / 2.0
    by = bbox.y2
    return cx / max(w, 1), by / max(h, 1)


class GeofencePolicy:
    def __init__(self, cfg: GeofenceConfig):
        self._zones_by_camera: dict[str, list[GeofenceZone]] = {}
        for raw in cfg.zones:
            poly = Polygon(tuple((float(x), float(y)) for x, y in raw["polygon"]))
            zone = GeofenceZone(raw["id"], raw["camera_id"], poly,
                                bool(raw.get("alert_when_inside",
                                           raw.get("restricted", True))))
            self._zones_by_camera.setdefault(zone.camera_id, []).append(zone)
        log.info("Geofencing enabled: %d zone(s) across %d camera(s)",
                 sum(len(v) for v in self._zones_by_camera.values()),
                 len(self._zones_by_camera))

    def zones_for(self, camera_id: str) -> list[GeofenceZone]:
        return self._zones_by_camera.get(camera_id, [])

    def trigger_zone(self, camera_id: str, bbox: BBox,
                     frame_w: int, frame_h: int) -> GeofenceZone | None:
        """Return the first zone whose restriction is triggered by this bbox, or None."""
        nx, ny = _foot_point(bbox, frame_w, frame_h)
        for zone in self.zones_for(camera_id):
            inside = zone.polygon.contains(nx, ny)
            if ((zone.alert_when_inside and inside)
                    or (not zone.alert_when_inside and not inside)):
                return zone
        return None

    def is_configured(self, camera_id: str) -> bool:
        return camera_id in self._zones_by_camera
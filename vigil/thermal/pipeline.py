"""Thermal perimeter pipeline."""

from __future__ import annotations

import cv2
import numpy as np

from vigil.domain import Alert, BBox, Frame, PersonDetection
from vigil.face.tracking import IoUTracker
from vigil.geofence import GeofencePolicy
from vigil.interfaces import AlertPublisher, PersonDetector
from vigil.policy import Cooldown


class ThermalPipeline:
    """Process thermal detections and publish perimeter alerts."""

    def __init__(
        self,
        camera_id: str,
        detector: PersonDetector,
        tracker: IoUTracker,
        geofence: GeofencePolicy | None,
        cooldown: Cooldown,
        publisher: AlertPublisher,
        process_every_n: int = 1,
    ):
        self.camera_id = camera_id
        self._detector = detector
        self._tracker = tracker
        self._geofence = geofence
        self._cooldown = cooldown
        self._publisher = publisher
        self._every = process_every_n
        self._count = 0
        self._last_detections: list[PersonDetection] = []

    def process(self, frame: Frame) -> np.ndarray:
        run_detection = self._count % self._every == 0
        if run_detection:
            detections = self._detector.detect(frame.image)
            tracks = self._tracker.update([d.bbox for d in detections])
            tracked: list[PersonDetection] = []
            for detection, track in zip(detections, tracks, strict=False):
                tracked.append(
                    PersonDetection(detection.bbox, track.id, detection.confidence)
                )
            self._last_detections = tracked
        triggered: list[tuple[PersonDetection, str]] = []
        for detection in self._last_detections:
            if self._geofence is not None:
                zone = self._geofence.trigger_zone(
                    self.camera_id,
                    detection.bbox,
                    frame.image.shape[1],
                    frame.image.shape[0],
                )
            else:
                zone = None
            if zone is None:
                continue
            key = f"perimeter:{self.camera_id}:{detection.track_id}"
            if not self._cooldown.ready(key):
                continue
            triggered.append((detection, zone.id))
        if not triggered:
            visualization = self._visualize(frame.image)
        else:
            first_detection, first_zone_id = triggered[0]
            visualization = self._visualize(
                frame.image, first_detection.bbox, first_zone_id
            )
        for detection, zone_id in triggered:
            alert = Alert(
                camera_id=self.camera_id,
                match=None,
                bbox=detection.bbox,
                timestamp=frame.timestamp,
                image=visualization,
                kind="perimeter",
                geofence_id=zone_id,
            )
            self._publisher.submit(alert)
        self._count += 1
        return visualization

    @staticmethod
    def _visualize(
        image: np.ndarray,
        bbox: BBox | None = None,
        zone_id: str | None = None,
    ) -> np.ndarray:
        if image.ndim == 2:
            normalized = cv2.normalize(
                image, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)
            output = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
        else:
            output = image.copy()
        if bbox is not None:
            cv2.rectangle(
                output,
                (bbox.x1, bbox.y1),
                (bbox.x2, bbox.y2),
                (0, 165, 255),
                2,
            )
            if zone_id:
                cv2.putText(
                    output,
                    f"ZONE:{zone_id}",
                    (bbox.x1, max(15, bbox.y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    1,
                    cv2.LINE_AA,
                )
        return output

"""Per-camera processing: analyze -> match -> track -> confirm -> render -> alert.

This module is the orchestration layer for one camera.  Expensive inference
runs only every N frames; the last detections are reused for display in between.
"""
from __future__ import annotations

import numpy as np

from vigil.domain import Alert, Detection, Frame
from vigil.face.tracking import IoUTracker
from vigil.fusion.coordinator import DualBiometricCoordinator
from vigil.geofence import GeofencePolicy
from vigil.interfaces import AlertPublisher, FaceAnalyzer, Matcher, Renderer
from vigil.policy import ConfirmationPolicy, Cooldown


class CameraPipeline:
    def __init__(
        self,
        camera_id: str,
        analyzer: FaceAnalyzer,
        matcher: Matcher,
        tracker: IoUTracker,
        policy: ConfirmationPolicy,
        cooldown: Cooldown,
        publisher: AlertPublisher,
        renderer: Renderer,
        process_every_n: int = 1,
        geofence: GeofencePolicy | None = None,
        coordinator: DualBiometricCoordinator | None = None,
        checkpoint_id: str | None = None):
        self.camera_id = camera_id
        self._analyzer, self._matcher, self._tracker = analyzer, matcher, tracker
        self._policy, self._cooldown = policy, cooldown
        self._publisher, self._renderer = publisher, renderer
        self._every_n = process_every_n
        self._count = 0
        self._last: list[Detection] | None = None
        self._geofence = geofence
        self._coord = coordinator
        self._checkpoint_id = checkpoint_id
        self._require_dual = (coordinator is not None
                         and checkpoint_id is not None
                         and coordinator.require_dual(checkpoint_id))

    def process(self, frame: Frame) -> np.ndarray:
        run = self._last is None or self._count % self._every_n == 0
        self._count += 1
        to_publish: list[Detection] = []
        if run:
            self._last, to_publish = self._analyze_and_track(frame.image)
        annotated = self._renderer.draw(frame.image, self._last or ())
        h, w = annotated.shape[:2]
        for d in to_publish:
            if d.match is None:
                continue
            zone = None
            if self._geofence is not None:
                if self._geofence.is_configured(self.camera_id):
                    zone = self._geofence.trigger_zone(self.camera_id, d.face.bbox, w, h)
                    if zone is None:
                        continue   # outside all zones → no alert
            ctx = dict(camera_id=self.camera_id, bbox=d.face.bbox,
                    timestamp=frame.timestamp, image=annotated,
                    geofence_id=zone.id if zone else None)

            if self._require_dual:
                # Face match alone is not sufficient — hand to coordinator.
                self._coord.register_face(self._checkpoint_id, d.match, ctx)
            else:
                self._publisher.submit(Alert(
                    camera_id=ctx["camera_id"], match=d.match, bbox=ctx["bbox"],
                    timestamp=ctx["timestamp"], image=ctx["image"], kind="match",
                    geofence_id=ctx["geofence_id"]))
        return annotated

    def _analyze_and_track(self, image: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        faces = self._analyzer.analyze(image)
        candidates = self._matcher.match([f.embedding for f in faces])
        tracks = self._tracker.update([f.bbox for f in faces])
        detections: list[Detection] = []
        to_alert: list[Detection] = []
        for face, cand, track in zip(faces, candidates, tracks, strict=False):
            track.history.append(cand)
            confirmed = self._policy.evaluate(track)
            det = Detection(face, track.id, cand, confirmed)
            detections.append(det)
            if confirmed and self._cooldown.ready(confirmed.entry_id):
                to_alert.append(det)
        return detections, to_alert

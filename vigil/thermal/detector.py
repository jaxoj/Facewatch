"""Thermal person detection."""

from __future__ import annotations

import cv2
import numpy as np

from vigil.config import ThermalConfig
from vigil.domain import BBox, PersonDetection


def _to_u8(thermal: np.ndarray) -> np.ndarray:
    """Convert an 8-bit or 16-bit thermal image to uint8."""
    if thermal.ndim == 3:
        thermal = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
    if thermal.dtype == np.uint8:
        return thermal
    source = thermal.astype(np.float32)
    low, high = np.percentile(source, 1), np.percentile(source, 99)
    if high <= low:
        return np.zeros(source.shape, dtype=np.uint8)
    return np.clip((source - low) / (high - low) * 255, 0, 255).astype(np.uint8)


class BlobPersonDetector:
    """Detect standing warm blobs with a conservative size/aspect filter."""

    def __init__(self, cfg: ThermalConfig):
        self._cfg = cfg
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False
        )

    def detect(self, image: np.ndarray) -> list[PersonDetection]:
        gray = _to_u8(image)
        height, width = gray.shape[:2]
        threshold = int(self._cfg.threshold_c * 255 / self._cfg.sensor_max_c)
        _, hot = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        if self._cfg.use_background_sub:
            foreground = self._bg.apply(gray)
        else:
            foreground = np.full_like(gray, 255)
        mask = cv2.bitwise_and(hot, foreground)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        detections: list[PersonDetection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (self._cfg.min_blob_px <= area <= self._cfg.max_blob_px):
                continue
            x, y, blob_width, blob_height = cv2.boundingRect(contour)
            aspect = blob_height / max(blob_width, 1)
            if not 1.2 <= aspect <= 4.5:
                continue
            bbox = BBox.from_xyxy(
                (x, y, x + blob_width, y + blob_height), width, height
            )
            detections.append(
                PersonDetection(bbox=bbox, track_id=0, confidence=0.0)
            )
        return detections

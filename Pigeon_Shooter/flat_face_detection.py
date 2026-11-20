"""Foreground-qualified quadrilateral faces, independent of a pretrained box label.

This recognizes a newly introduced flat rectangular object, not its material or 3D
identity. A book/card can satisfy the same geometry. Capture a fixed empty scene first.
"""

import cv2
import numpy as np

from aiming import box_iou
from box_detection import Detection


class FlatFaceDetector:
    def __init__(self):
        self.clear()

    def clear(self):
        self.background = None
        self.message = "FLAT FACES: remove target, press B to capture background"

    def capture(self, frame):
        self.background = cv2.GaussianBlur(frame, (5, 5), 0)
        self.message = "FLAT FACES: background captured; introduce the target"

    def detect(self, frame):
        if self.background is None:
            return []
        if frame.shape != self.background.shape:
            self.clear()
            self.message = "FLAT FACES: image size changed; capture background again"
            return []
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        # Compensate a global brightness shift without requiring a particular color.
        shift = np.median((blurred.astype(np.int16) - self.background.astype(np.int16)).reshape(-1, 3), axis=0)
        difference = np.max(np.abs(blurred.astype(np.float32)
                                   - self.background.astype(np.float32) - shift), axis=2)
        changed = (difference > 25).astype(np.uint8)
        if changed.mean() > 0.55:
            self.message = "FLAT FACES: scene changed too much; clear target and recapture B"
            return []

        height, width = frame.shape[:2]
        edges = np.zeros((height, width), np.uint8)
        for channel in cv2.split(blurred):
            edges |= cv2.Canny(channel, 25, 75)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        proposals = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 650 <= area <= width * height * 0.20:
                continue
            polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            vertices = polygon[:, 0, :].astype(float)
            sides = np.roll(vertices, -1, axis=0) - vertices
            lengths = np.linalg.norm(sides, axis=1)
            if min(lengths) < 18 or max(lengths) / min(lengths) > 5:
                continue
            cosines = np.abs(np.sum(sides * np.roll(sides, 1, axis=0), axis=1)
                             / (lengths * np.roll(lengths, 1)))
            if max(cosines) > 0.65:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(polygon)
            if rw * rh <= 0 or area / (rw * rh) < 0.75:
                continue
            x, y, w, h = cv2.boundingRect(polygon)
            if x < 2 or y < 2 or x + w >= width - 2 or y + h >= height - 2:
                continue
            mask = np.zeros((h, w), np.uint8)
            local = polygon - np.array([[[x, y]]], dtype=np.int32)
            cv2.fillConvexPoly(mask, local, 255)
            mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
            inside = mask > 0
            if inside.sum() < 400:
                continue
            # A static screen/poster already present in the baseline is not a target.
            foreground_fraction = float(changed[y:y+h, x:x+w][inside].mean())
            if foreground_fraction < 0.55:   # was 0.70 — box may partially overlap person
                continue
            # Require a largely plain face. Vivid-colored cardboard passes easily;
            # patterned backgrounds or people do not.
            pixels = blurred[y:y+h, x:x+w][inside].astype(float)
            median = np.median(pixels, axis=0)
            plain_fraction = np.mean(np.max(np.abs(pixels - median), axis=1) < 55)   # was 45 px tolerance
            if plain_fraction < 0.65:   # was 0.75 — slightly relaxed for lit cardboard surfaces
                continue
            proposals.append((area, Detection((x, y, x + w, y + h),
                                               float(min(foreground_fraction, plain_fraction)),
                                               0, source="FLAT-FACE")))
        distinct = []
        for _, detection in sorted(proposals, key=lambda p: p[0], reverse=True):
            if not any(box_iou(detection.bbox, d.bbox) > 0.5 for d in distinct):
                distinct.append(detection)
        self.message = f"FLAT FACES: {len(distinct)} foreground rectangles; B recaptures background"
        return distinct

"""Semantic box filtering and temporal target association, without hardware access."""

from collections import deque
from dataclasses import dataclass, field
import math

from aiming import box_iou


BOX_CLASSES = (
    # Core box / package vocabulary YOLO-World responds to best
    "box", "cardboard box", "plastic box", "carton", "package",
    # Rectangular / flat-face descriptions
    "rectangular box", "flat cardboard", "cardboard sheet", "rectangular cardboard",
    "foam board", "cardboard target", "paper board",
    # Bright / colored variants (the target is vivid green in the lab)
    "colored box", "green box", "yellow box",
    # Generic container fall-backs
    "container", "crate", "packaging box",
)
OTHER_CLASSES = (
    "person", "hand", "laptop", "computer monitor", "wall", "door", "chair", "table", "book",
)
MODEL_CLASSES = BOX_CLASSES + OTHER_CLASSES
DEFAULT_CONFIDENCE = 0.15
MIN_CONFIDENCE = 0.05
PROPOSAL_CONFIDENCE = 0.05


@dataclass(frozen=True)
class Detection:
    bbox: tuple
    confidence: float
    class_id: int
    source: str = "YOLO"

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def area(self):
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])

    def candidate(self, selected=False):
        if self.source == "FLAT-FACE":
            return (self.confidence * 1000, *self.center, *self.bbox, self.confidence,
                    "FLAT-FACE" + (" SELECTED" if selected else ""))
        return (self.confidence * 1000, *self.center, *self.bbox, self.confidence,
                "CLICK-SELECTED" if selected else "AUTO-YOLO")


@dataclass
class Track:
    identifier: int
    detection: Detection
    first_seen: float
    last_seen: float
    streak: int = 1
    fresh: bool = True
    confirmed: bool = False
    scores: deque = field(default_factory=lambda: deque(maxlen=5))
    votes: deque = field(default_factory=lambda: deque(maxlen=6))

    @property
    def score(self):
        return sum(self.scores) / len(self.scores)


class BoxTargetSelector:
    def __init__(self, width, height, confirm_frames=4, confirm_seconds=0.20,
                 lost_grace=0.50, max_frame_gap=1.0):
        self.width, self.height = width, height
        self.confirm_frames = confirm_frames
        self.confirm_seconds = confirm_seconds
        self.lost_grace = lost_grace
        self.max_frame_gap = max_frame_gap
        self.reset()

    def reset(self):
        self.tracks = []
        self.active_id = None
        self.selected_manually = False
        self.next_id = 1
        self.proposals = []
        self.counts = {}
        self.best_box_score = 0.0
        self.best_prediction = None
        self.threshold = DEFAULT_CONFIDENCE

    def valid_geometry(self, detection):
        x1, y1, x2, y2 = detection.bbox
        w, h = x2 - x1, y2 - y1
        return (0 <= x1 < x2 <= self.width and 0 <= y1 < y2 <= self.height
                and w >= 16 and h >= 16
                and 350 <= w * h <= self.width * self.height * 0.70
                and 0.20 <= w / h <= 5.0)

    def filter(self, detections, confidence, ignored_centers):
        self.counts = dict(raw=0, non_box=0, confidence=0, geometry=0, ignored=0, duplicates=0)
        self.best_box_score = 0.0
        self.best_prediction = None
        self.threshold = confidence
        accepted = []
        for detection in detections:
            self.counts["raw"] += 1
            if math.isfinite(detection.confidence):
                if self.best_prediction is None or detection.confidence > self.best_prediction.confidence:
                    self.best_prediction = detection
                if 0 <= detection.class_id < len(BOX_CLASSES):
                    self.best_box_score = max(self.best_box_score, detection.confidence)
            if not 0 <= detection.class_id < len(BOX_CLASSES):
                self.counts["non_box"] += 1
                continue
            if not math.isfinite(detection.confidence) or detection.confidence < confidence:
                self.counts["confidence"] += 1
                continue
            if not self.valid_geometry(detection):
                self.counts["geometry"] += 1
                continue
            cx, cy = detection.center
            if any(math.hypot(cx - x, cy - y) < 55 for x, y in ignored_centers):
                self.counts["ignored"] += 1
                continue
            accepted.append(detection)
        # Synonymous prompts can return the same object several times in ONE frame.
        # They must not become separate votes or separate targets.
        distinct = []
        for detection in sorted(accepted, key=lambda d: d.confidence, reverse=True):
            if any(box_iou(detection.bbox, other.bbox) >= 0.50 for other in distinct):
                self.counts["duplicates"] += 1
            else:
                distinct.append(detection)
        self.proposals = distinct
        return distinct

    @property
    def confirmed(self):
        return [track for track in self.tracks if track.fresh and track.confirmed]

    @property
    def target(self):
        return next((track.detection for track in self.confirmed if track.identifier == self.active_id), None)

    def select_at(self, x, y):
        containing = [track for track in self.confirmed
                      if track.detection.bbox[0] <= x <= track.detection.bbox[2]
                      and track.detection.bbox[1] <= y <= track.detection.bbox[3]]
        if not containing:
            return False
        selected = min(containing, key=lambda track: track.detection.area)
        self.active_id = selected.identifier
        self.selected_manually = True
        return True

    def update(self, detections, now, confidence=DEFAULT_CONFIDENCE, ignored_centers=()):
        if not math.isclose(confidence, self.threshold, abs_tol=1e-9):
            self.reset()
        detections = self.filter(detections, confidence, ignored_centers)
        self.tracks = [track for track in self.tracks if 0 <= now - track.last_seen <= self.max_frame_gap]
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, detection in enumerate(detections):
                ratio = detection.area / track.detection.area
                overlap = box_iou(track.detection.bbox, detection.bbox)
                old_center, new_center = track.detection.center, detection.center
                distance = math.hypot(old_center[0] - new_center[0], old_center[1] - new_center[1])
                a, b, c, d = track.detection.bbox
                old_diagonal = math.hypot(c - a, d - b)
                a, b, c, d = detection.bbox
                new_diagonal = math.hypot(c - a, d - b)
                # Whole-box and front-face predictions may alternate. Associate
                # overlapping, center-stable results without treating them as new objects.
                center_stable = distance <= max(12, 0.30 * min(old_diagonal, new_diagonal))
                if 0.25 <= ratio <= 4.0 and (overlap >= 0.25 or (overlap >= 0.15 and center_stable)):
                    pairs.append((overlap, ti, di))
        matched_tracks, matched_detections = set(), set()
        for _, ti, di in sorted(pairs, reverse=True):
            if ti in matched_tracks or di in matched_detections:
                continue
            track, detection = self.tracks[ti], detections[di]
            recent_hits = [time for time, hit in track.votes if hit]
            if not recent_hits:
                track.first_seen = now
                track.scores.clear()
                track.votes.clear()
            if track.fresh:
                track.streak += 1
            else:
                track.streak = 1
            track.detection = detection
            track.last_seen = now
            track.scores.append(detection.confidence)
            track.votes.append((now, True))
            track.fresh = True
            hit_count = sum(hit for _, hit in track.votes)
            track.confirmed = (hit_count >= self.confirm_frames
                               and now - track.first_seen >= self.confirm_seconds - 1e-9)
            matched_tracks.add(ti)
            matched_detections.add(di)
        for ti, track in enumerate(self.tracks):
            if ti not in matched_tracks:
                track.fresh = False
                track.confirmed = False
                track.streak = 0
                track.votes.append((now, False))
        for di, detection in enumerate(detections):
            if di not in matched_detections:
                track = Track(self.next_id, detection, now, now)
                track.scores.append(detection.confidence)
                track.votes.append((now, True))
                self.tracks.append(track)
                self.next_id += 1

        active = next((track for track in self.tracks if track.identifier == self.active_id), None)
        if active is None or now - active.last_seen > self.lost_grace:
            self.active_id = None
            self.selected_manually = False
        # Keep a confirmed target even if another box's confidence becomes higher.
        # A missing target gets a short identity grace, but never a stale aim/shot.
        if self.active_id is None and self.confirmed:
            self.active_id = max(self.confirmed, key=lambda track: track.score).identifier
        return self.target

    def status(self):
        if self.target is not None:
            return "BOX CONFIRMED" + (" (click-selected)" if self.selected_manually else "")
        if self.active_id is not None:
            return "TARGET LOST - waiting for fresh box confirmation"
        pending = [sum(hit for _, hit in track.votes) for track in self.tracks if track.fresh]
        if pending:
            return f"Checking box: {min(max(pending), self.confirm_frames)}/{self.confirm_frames} recent hits; >= {self.confirm_seconds:.2f}s"
        return "NO CONFIRMED BOX"

    def diagnostics(self):
        best = self.best_prediction
        if best is None:
            top = "none"
        else:
            name = MODEL_CLASSES[best.class_id] if 0 <= best.class_id < len(MODEL_CLASSES) else "other"
            top = f"{name} {best.confidence:.0%}"
        return (f"best box={self.best_box_score:.0%} threshold={self.threshold:.0%} "
                f"low={self.counts.get('confidence',0)} | top={top}")

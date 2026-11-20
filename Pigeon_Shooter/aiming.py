"""Camera geometry and measured calibration, independent of camera/serial startup."""

import json
from pathlib import Path

import cv2
import numpy as np
from mounting import CalibrationSetup


PULSE_MIN, PULSE_MAX = 600, 2400
BASE_PAN = (1820, 1180)
BASE_TILT = (1220, 1780)


def valid_box(box, width, height):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    # Position is not a semantic filter: boxes near the top are still targets.
    return (w >= 18 and h >= 18 and 500 <= w * h <= width * height * 0.75
            and 0.2 <= w / h <= 5.0)


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union else 0.0


class ShapeDetector:
    """Stationary, color-independent rectangle/cuboid proposals, not semantic AI."""

    def __init__(self):
        self.previous = []

    def reset(self):
        self.previous = []

    def detect(self, frame):
        height, width = frame.shape[:2]
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        edges = np.zeros((height, width), dtype=np.uint8)
        # Different colors can have identical grayscale brightness. Preserve edges
        # in every channel without requiring a particular box color.
        for channel in cv2.split(blurred):
            edges = cv2.bitwise_or(edges, cv2.Canny(channel, 20, 60))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE,
                                 np.ones((3, 3), dtype=np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        proposals = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 500:
                continue
            perimeter = cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
            if not 4 <= len(polygon) <= 6 or not cv2.isContourConvex(polygon):
                continue
            x, y, w, h = cv2.boundingRect(polygon)
            box = (x, y, x + w, y + h)
            if not valid_box(box, width, height) or area / (w * h) < 0.60:
                continue
            proposals.append((area, box))

        # Nested edge contours must not count as separate targets or confirmations.
        distinct = []
        for _, box in sorted(proposals, reverse=True):
            if not any(box_iou(box, other) > 0.65 for other in distinct):
                distinct.append(box)
        current, confirmed = [], []
        used = set()
        for box in distinct:
            matches = [(box_iou(box, old), i, count)
                       for i, (old, count) in enumerate(self.previous) if i not in used]
            overlap, index, count = max(matches, default=(0, -1, 0))
            count = count + 1 if overlap > 0.45 else 1
            if overlap > 0.45:
                used.add(index)
            current.append((box, count))
            if count >= 3:
                confirmed.append(box)
        self.previous = current
        return confirmed


class AimCalibration:
    """Fit camera spot coordinates -> servo pulses on one fixed target plane."""

    def __init__(self, path, width, height, setup=None):
        self.path = Path(path)
        self.width, self.height = width, height
        self.setup = setup
        self.fitted_setup = None
        self.ignored_saved_calibration = False
        self.pan_offset_us = 0
        self.tilt_offset_us = 0
        self.span_scale = 1.0
        self.matrix = None
        self.samples = []
        self.method = "affine"
        self.control_points = np.empty((0, 4))
        self.triangles = []
        self.fit_info = {}
        self.load_message = "Using estimated mapping; measure laser deviation with K."
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Calibration must be a JSON object.")
                if self.setup is not None:
                    key = "calibration_context" if data.get("matrix") is not None else "recording_context"
                    try:
                        saved_setup = CalibrationSetup.from_dict(data.get(key))
                        matches = self.setup.accepts(saved_setup) if data.get("matrix") is not None else (
                            self.setup.same_mount(saved_setup)
                            and self.setup.target_distance_mm == saved_setup.target_distance_mm)
                        # Accept both affine and piecewise_linear fits for a fixed plane.
                        if data.get("frame_size") != [width, height]:
                            matches = False
                    except (KeyError, TypeError, ValueError):
                        matches = False
                    if not matches:
                        self.ignored_saved_calibration = True
                        self.load_message = "Previous mapping ignored: mounting, target plane, or resolution missing/changed/incompatible. Collect fixed-plane points for this mount."
                        return
                    if data.get("matrix") is not None:
                        self.fitted_setup = saved_setup
                if not all(np.isfinite(float(data.get(name, default))) for name, default in (
                        ("pan_offset_us", 0), ("tilt_offset_us", 0), ("span_scale", 1.0))):
                    raise ValueError("Calibration offsets and scale must be finite.")
                self.pan_offset_us = int(np.clip(float(data.get("pan_offset_us", 0)), -900, 900))
                self.tilt_offset_us = int(np.clip(float(data.get("tilt_offset_us", 0)), -900, 900))
                self.span_scale = float(np.clip(float(data.get("span_scale", 1.0)), 0.4, 1.8))
                if data.get("frame_size") == [width, height]:
                    matrix = np.asarray(data.get("matrix"), dtype=float)
                    if matrix.shape == (3, 2) and np.isfinite(matrix).all():
                        self.matrix = matrix
                    for sample in data.get("samples", []):
                        values = np.asarray(sample, dtype=float)
                        if (values.shape == (4,) and np.isfinite(values).all()
                                and 0 <= values[0] < width and 0 <= values[1] < height
                                and np.all((values[2:] >= PULSE_MIN) & (values[2:] <= PULSE_MAX))):
                            self.samples.append(values.tolist())
                    self.fit_info = data.get("fit_info", {})
                    if data.get("method") == "piecewise_linear" and self.matrix is not None:
                        self.control_points = np.asarray(data.get("control_points"), dtype=float)
                        self.triangles = self.make_mesh(self.control_points)
                        self.method = "piecewise_linear"
                    self.load_message = ("Measured mapping loaded." if self.matrix is not None
                                         else "Saved offsets loaded; no measured mapping yet.")
                    if self.method == "piecewise_linear":
                        self.load_message = f"Local measured map loaded ({len(self.control_points)} points); AUTO shots limited to measured area."
                else:
                    self.load_message = "Legacy offsets loaded; measured map requires matching camera resolution."
            except (OSError, ValueError, TypeError, OverflowError) as exc:
                self.pan_offset_us = self.tilt_offset_us = 0
                self.span_scale = 1.0
                self.matrix, self.samples = None, []
                self.method, self.triangles, self.fit_info = "affine", [], {}
                self.control_points = np.empty((0, 4))
                self.fitted_setup = None
                self.load_message = f"Could not load calibration; using defaults: {exc}"

    def save(self):
        if self.ignored_saved_calibration and self.path.exists():
            # Preserve the user's previous map before a new-mount recording replaces it.
            payload = self.path.read_bytes()
            index = 0
            while True:
                suffix = "" if index == 0 else f"_{index}"
                backup = self.path.with_name(self.path.stem + f".before_mount_change{suffix}.json")
                if not backup.exists():
                    backup.write_bytes(payload)
                    break
                if backup.read_bytes() == payload:
                    break
                index += 1
            self.ignored_saved_calibration = False
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps({
            "pan_offset_us": self.pan_offset_us,
            "tilt_offset_us": self.tilt_offset_us,
            "span_scale": self.span_scale,
            "frame_size": [self.width, self.height],
            "matrix": None if self.matrix is None else self.matrix.tolist(),
            "samples": self.samples,
            "method": self.method,
            "control_points": self.control_points.tolist(),
            "fit_info": self.fit_info,
            "calibration_context": self.fitted_setup.to_dict() if self.fitted_setup else None,
            "recording_context": self.setup.to_dict() if self.setup else None,
        }, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def basis(self, x, y):
        return np.array([1.0, x / max(self.width - 1, 1) - 0.5,
                         y / max(self.height - 1, 1) - 0.5])

    def map(self, x, y):
        basis = self.basis(np.clip(x, 0, self.width - 1), np.clip(y, 0, self.height - 1))
        if self.matrix is None:
            pulses = np.array([(BASE_PAN[0] + BASE_PAN[1]) / 2,
                               (BASE_TILT[0] + BASE_TILT[1]) / 2])
            pulses += self.span_scale * np.array([
                basis[1] * (BASE_PAN[1] - BASE_PAN[0]),
                basis[2] * (BASE_TILT[1] - BASE_TILT[0])])
        else:
            # Independent gains and cross-axis terms correct rotation/skew as well as offset.
            pulses = self.matrix[0] + self.span_scale * (basis[1:] @ self.matrix[1:])
            if self.method == "piecewise_linear":
                weights = self.mesh_weights(x, y)
                if weights is not None:
                    indices, barycentric = weights
                    measured = barycentric @ self.control_points[indices, 2:]
                    pulses = self.matrix[0] + self.span_scale * (measured - self.matrix[0])
        pulses += [self.pan_offset_us, self.tilt_offset_us]
        return tuple(int(value) for value in np.rint(np.clip(pulses, PULSE_MIN, PULSE_MAX)))

    def add_sample(self, spot_x, spot_y, pan_us, tilt_us):
        # Record the actual observed spot, not the requested crosshair coordinate.
        if not (0 <= spot_x < self.width and 0 <= spot_y < self.height):
            raise ValueError("Laser spot must be inside the camera image.")
        if not (PULSE_MIN <= pan_us <= PULSE_MAX and PULSE_MIN <= tilt_us <= PULSE_MAX):
            raise ValueError("Servo pulses are outside the configured range.")
        self.samples.append([float(spot_x), float(spot_y), int(pan_us), int(tilt_us)])
        self.save()

    def make_mesh(self, samples):
        if (samples.ndim != 2 or samples.shape[1] != 4 or len(samples) < 5
                or not np.isfinite(samples).all()
                or np.any(samples[:, :2] < 0)
                or np.any(samples[:, 0] >= self.width) or np.any(samples[:, 1] >= self.height)
                or np.any(samples[:, 2:] < PULSE_MIN) or np.any(samples[:, 2:] > PULSE_MAX)):
            raise ValueError("Invalid local calibration control points.")
        coordinates = samples[:, :2]
        if len(np.unique(coordinates, axis=0)) != len(samples):
            raise ValueError("Local calibration requires unique target coordinates; resolve duplicate measurements first.")
        hull = cv2.convexHull(coordinates.astype(np.float32), returnPoints=False).ravel().tolist()
        triangles = [(hull[0], hull[i], hull[i + 1]) for i in range(1, len(hull) - 1)]
        # Start with the complete convex hull, then split triangles at interior points.
        # Subdiv2D can omit skinny hull triangles near its artificial outer vertices.
        for index in range(len(samples)):
            if index in hull:
                continue
            containing = []
            for triangle in triangles:
                system = np.vstack((coordinates[list(triangle)].T, np.ones(3)))
                weights = np.linalg.solve(system, [*coordinates[index], 1.0])
                if np.all(weights >= -1e-7):
                    containing.append(triangle)
            if not containing:
                raise ValueError("Cannot place a measurement inside the calibrated area.")
            for triangle in containing:
                triangles.remove(triangle)
                for a, b in zip(triangle, triangle[1:] + triangle[:1]):
                    candidate = (a, b, index)
                    system = np.vstack((coordinates[list(candidate)].T, np.ones(3)))
                    if abs(np.linalg.det(system)) > 1e-7:
                        triangles.append(candidate)
        if not triangles or set(i for triangle in triangles for i in triangle) != set(range(len(samples))):
            raise ValueError("Cannot triangulate the measured area; use well-spread, non-collinear points.")
        return sorted(set(tuple(sorted(triangle)) for triangle in triangles))

    def mesh_weights(self, x, y):
        for indices in self.triangles:
            vertices = self.control_points[list(indices), :2]
            system = np.vstack((vertices.T, np.ones(3)))
            barycentric = np.linalg.solve(system, [x, y, 1.0])
            if np.all(barycentric >= -1e-7) and np.all(barycentric <= 1 + 1e-7):
                return list(indices), barycentric
        return None

    def covers(self, x, y):
        """Local maps support automatic targeting only inside the measured convex hull."""
        if self.setup is not None and (self.matrix is None or self.fitted_setup is None):
            return False
        return self.method != "piecewise_linear" or self.mesh_weights(x, y) is not None

    def fit(self, method="affine", fit_setup=None):
        context = fit_setup or self.setup
        if self.setup is not None:
            # Piecewise-linear is allowed for fixed-plane mounts when affine RMS
            # exceeds ~6px (servo non-linearity / gear slack larger than the affine model).
            context.require_fixed_plane()
            if not self.setup.accepts(context):
                raise ValueError("Fit mounting or target distance does not match the current setup.")
        if method not in ("affine", "piecewise_linear", "auto"):
            raise ValueError(f"Unknown calibration method: {method}")
        if len(self.samples) < 5:
            raise ValueError("Collect at least 5 spots spread across the target plane (9 recommended).")
        samples = np.asarray(self.samples, dtype=float)
        design = np.array([self.basis(x, y) for x, y in samples[:, :2]])
        if (np.ptp(design[:, 1]) < 0.35 or np.ptp(design[:, 2]) < 0.35
                or np.linalg.matrix_rank(design) < 3 or np.linalg.cond(design) > 30):
            raise ValueError("Samples are too clustered/collinear: cover left/right and top/bottom.")
        matrix, _, _, _ = np.linalg.lstsq(design, samples[:, 2:], rcond=None)
        jacobian = matrix[1:].T
        if np.linalg.matrix_rank(jacobian) < 2 or np.linalg.cond(jacobian) > 30:
            raise ValueError("Measurements do not describe two independent servo axes; recheck spot clicks.")
        residual_us = design @ matrix - samples[:, 2:]
        residual_pixels = residual_us @ np.linalg.inv(jacobian).T
        residual_pixels *= [self.width - 1, self.height - 1]
        rms = float(np.sqrt(np.mean(np.sum(residual_pixels ** 2, axis=1))))
        if rms > 15 and method == "affine":
            raise ValueError(f"Fit error is {rms:.1f}px RMS (>15px); clear samples and remeasure at one distance.")
        use_local = method == "piecewise_linear" or (method == "auto" and rms > 6)
        triangles = self.make_mesh(samples) if use_local else []
        self.matrix = matrix
        self.samples = samples.tolist()
        self.method = "piecewise_linear" if use_local else "affine"
        self.control_points = samples.copy() if use_local else np.empty((0, 4))
        self.triangles = triangles
        self.fitted_setup = context
        self.fit_info = {"method": self.method, "sample_count": len(samples),
                         "affine_rms_px": rms,
                         "affine_residual_us": residual_us.tolist(),
                         "affine_equivalent_residual_px": residual_pixels.tolist()}
        self.pan_offset_us = self.tilt_offset_us = 0
        self.span_scale = 1.0
        self.save()
        return rms

    def reset(self):
        self.pan_offset_us = self.tilt_offset_us = 0
        self.span_scale = 1.0
        self.matrix, self.samples = None, []
        self.method, self.triangles, self.fit_info = "affine", [], {}
        self.control_points = np.empty((0, 4))
        self.fitted_setup = None
        self.save()

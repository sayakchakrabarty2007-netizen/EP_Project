"""Physical mounting and the declared fixed target plane for empirical calibration.

Distances are metadata, not a second pulse correction. Aligned measurements already
include parallax at their calibration plane. Pixel coordinates alone do not give depth.
"""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class CalibrationSetup:
    mount_id: str = "webcam_vertical_140mm_v1"
    laser_above_camera_mm: float = 140.0
    laser_right_of_camera_mm: float = 0.0
    target_distance_mm: float = None

    def __post_init__(self):
        if not isinstance(self.mount_id, str) or not self.mount_id.strip():
            raise ValueError("A mounting ID is required.")
        for name in ("laser_above_camera_mm", "laser_right_of_camera_mm"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite.")
        if self.target_distance_mm is not None:
            if not math.isfinite(float(self.target_distance_mm)) or self.target_distance_mm <= 0:
                raise ValueError("Target distance must be positive millimetres measured from the camera.")

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Mounting metadata is missing.")
        distance = data.get("target_distance_mm")
        if distance in (None, ""):
            distance = None
        else:
            distance = float(distance)
        setup = cls(str(data["mount_id"]), float(data["laser_above_camera_mm"]),
                    float(data["laser_right_of_camera_mm"]), distance)
        if setup.target_distance_mm is not None and data.get("target_geometry") != "fixed_plane":
            raise ValueError("Calibration must declare a fixed target plane, not floating targets.")
        return setup

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def at_distance(self, distance_mm):
        return replace(self, target_distance_mm=float(distance_mm))

    def to_dict(self):
        return {
            "mount_id": self.mount_id,
            "laser_above_camera_mm": self.laser_above_camera_mm,
            "laser_right_of_camera_mm": self.laser_right_of_camera_mm,
            "target_distance_mm": self.target_distance_mm,
            "target_geometry": "fixed_plane" if self.target_distance_mm is not None else "unspecified",
        }

    def same_mount(self, other):
        return (self.mount_id == other.mount_id
                and math.isclose(self.laser_above_camera_mm, other.laser_above_camera_mm, abs_tol=0.01)
                and math.isclose(self.laser_right_of_camera_mm, other.laser_right_of_camera_mm, abs_tol=0.01))

    def require_fixed_plane(self):
        if self.target_distance_mm is None:
            raise ValueError("Target distance is unknown. Restart calibration with --distance-mm and keep the board fixed at that distance.")

    def accepts(self, fitted):
        """AUTO may use a saved plane when no runtime distance was supplied; it is not depth sensing."""
        return (self.same_mount(fitted) and fitted.target_distance_mm is not None
                and (self.target_distance_mm is None
                     or math.isclose(self.target_distance_mm, fitted.target_distance_mm, abs_tol=0.1)))

    def describe(self):
        plane = (f"fixed target plane {self.target_distance_mm:g}mm"
                 if self.target_distance_mm is not None else "target distance unspecified")
        return (f"laser {self.laser_above_camera_mm:g}mm above lens, "
                f"horizontal offset {self.laser_right_of_camera_mm:g}mm | {plane}")

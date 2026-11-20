"""Per-target click-and-nudge measurements, saved after every click and adjustment."""

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from aiming import AimCalibration, PULSE_MIN, PULSE_MAX
from calibration_fit import fit_recorded_points


FIELDS = (
    "id", "session_id", "selected_at", "updated_at", "status", "saved_reason",
    "frame_width", "frame_height", "target_x", "target_y",
    "base_pan_us", "base_tilt_us", "pan_us", "tilt_us",
    "pan_offset_us", "tilt_offset_us", "nudge_count", "simulation", "used_for_fit",
    "mount_id", "laser_above_camera_mm", "laser_right_of_camera_mm",
    "target_distance_mm", "target_geometry",
)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class NudgeCalibration:
    def __init__(self, calibration):
        self.calibration = calibration
        self.json_path = calibration.path.with_name("calibration_points.json")
        self.csv_path = calibration.path.with_name("calibration_points.csv")
        self.session_id = str(uuid4())
        self.active = None
        self.points = []
        self.csv_export_pending = False
        self.csv_export_error = ""
        self.next_csv_retry_at = 0
        if self.json_path.exists():
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("points"), list):
                raise ValueError(f"Invalid point log: {self.json_path}")
            self.points = data["points"]
            self.csv_export_pending = bool(self.points)

    @property
    def target(self):
        if self.active is None:
            return None
        return self.active["target_x"], self.active["target_y"]

    @property
    def pulses(self):
        if self.active is None:
            return None
        return self.active["pan_us"], self.active["tilt_us"]

    def persist(self):
        # Atomic replacement leaves a readable log even if the program is interrupted.
        temporary = self.json_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"version": 1, "points": self.points}, indent=2),
                             encoding="utf-8")
        temporary.replace(self.json_path)
        # JSON is the durable source of truth. A spreadsheet can lock its CSV view.
        self.csv_export_pending = True
        self.retry_csv_export()

    def write_csv(self, path=None):
        path = Path(path) if path is not None else self.csv_path
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(self.points)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(output.getvalue(), encoding="utf-8", newline="")
        temporary.replace(path)

    def retry_csv_export(self, force=False):
        if not self.csv_export_pending:
            return True
        now = time.monotonic()
        if not force and now < self.next_csv_retry_at:
            return False
        try:
            self.write_csv()
        except OSError as exc:
            if not self.csv_export_error:
                print(f"[CSV PENDING] JSON saved. Cannot update {self.csv_path.name}: {exc}. "
                      "Close the CSV/spreadsheet; export will retry automatically.", flush=True)
            self.csv_export_error = str(exc)
            self.next_csv_retry_at = now + 1.0
            return False
        if self.csv_export_error:
            print(f"[CSV UPDATED] {self.csv_path}", flush=True)
        self.csv_export_pending = False
        self.csv_export_error = ""
        self.next_csv_retry_at = 0
        return True

    def select(self, x, y, simulation=False, accept_previous=True):
        if not (0 <= x < self.calibration.width and 0 <= y < self.calibration.height):
            raise ValueError("Target must be inside the camera image.")
        previous = self.finish("next_click", accept=accept_previous)
        pan, tilt = map(int, self.calibration.map(x, y))
        self.active = {
            "id": str(uuid4()), "session_id": self.session_id,
            "selected_at": timestamp(), "updated_at": timestamp(),
            "status": "adjusting", "saved_reason": "",
            "frame_width": self.calibration.width, "frame_height": self.calibration.height,
            "target_x": int(x), "target_y": int(y),
            "base_pan_us": pan, "base_tilt_us": tilt, "pan_us": pan, "tilt_us": tilt,
            "pan_offset_us": 0, "tilt_offset_us": 0, "nudge_count": 0,
            "simulation": bool(simulation), "used_for_fit": False,
        }
        if self.calibration.setup is not None:
            self.active.update(self.calibration.setup.to_dict())
        self.points.append(self.active)
        self.persist()
        return previous

    def nudge(self, key, step=2):
        if self.active is None:
            raise ValueError("Left-click a target first.")
        deltas = {"w": (0, -step), "s": (0, step), "a": (step, 0), "d": (-step, 0)}
        if key not in deltas:
            raise ValueError("Nudge must be w, a, s or d.")
        dx, dy = deltas[key]
        point = self.active
        point["pan_us"] = int(np.clip(point["pan_us"] + dx, PULSE_MIN, PULSE_MAX))
        point["tilt_us"] = int(np.clip(point["tilt_us"] + dy, PULSE_MIN, PULSE_MAX))
        point["pan_offset_us"] = point["pan_us"] - point["base_pan_us"]
        point["tilt_offset_us"] = point["tilt_us"] - point["base_tilt_us"]
        point["nudge_count"] += 1
        point["updated_at"] = timestamp()
        self.persist()
        return self.pulses

    def finish(self, reason, accept=True):
        if self.active is None:
            return None
        point = self.active
        # The operator's next click/quit asserts alignment; there is no spot detector here.
        if accept and not point["simulation"] and not point["used_for_fit"]:
            self.calibration.add_sample(point["target_x"], point["target_y"],
                                        point["pan_us"], point["tilt_us"])
            point["used_for_fit"] = True
        point["status"] = "saved" if accept else "unconfirmed"
        point["saved_reason"] = reason
        point["updated_at"] = timestamp()
        self.persist()
        self.active = None
        return point

    def fit_latest(self):
        # Use piecewise_linear so each measured point has near-zero residual.
        # With MG90S servos the affine model systematically fails at center; local
        # barycentric interpolation between triangulated control points removes that error.
        report = fit_recorded_points(self.calibration, self.points, method="piecewise_linear")
        report_path = self.calibration.path.with_name("calibration_fit_report.json")
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def main():
    parser = argparse.ArgumentParser(description="Export the saved JSON point history without camera/servo access.")
    parser.add_argument("--export-csv", action="store_true", required=True)
    parser.add_argument("--output", type=Path, help="Optional alternate CSV filename")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    session = NudgeCalibration(AimCalibration(directory / "turret_calibration.json", 640, 480))
    if not session.json_path.exists():
        parser.exit(1, f"No saved point history at {session.json_path}\n")
    try:
        session.write_csv(args.output)
    except OSError as exc:
        parser.exit(1, f"Could not export CSV: {exc}. Close the spreadsheet or choose another --output filename.\n")
    print(f"Exported {len(session.points)} points to {args.output or session.csv_path}")


if __name__ == "__main__":
    main()

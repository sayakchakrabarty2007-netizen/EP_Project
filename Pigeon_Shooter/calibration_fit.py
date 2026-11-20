"""Apply one recorded calibration session without opening the camera or serial port."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from aiming import AimCalibration, PULSE_MIN, PULSE_MAX
from mounting import CalibrationSetup


def read_points(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select_session(points, width, height, session_id=None):
    real = [point for point in points
            if str(point.get("simulation", True)).lower() == "false"
            and int(point.get("frame_width", 0)) == width
            and int(point.get("frame_height", 0)) == height]
    if not real:
        raise ValueError("No real calibration points match the camera resolution.")
    session_id = session_id or real[-1]["session_id"]
    chosen = {}
    for point in real:
        if point.get("session_id") != session_id or point.get("status") != "saved":
            continue
        if point.get("saved_reason") in ("reset", "clear_fit_samples"):
            continue
        # An accidental extra click must not become an unadjusted calibration point.
        if int(point.get("nudge_count", 0)) == 0 and point.get("saved_reason") == "next_click":
            continue
        values = np.array([point["target_x"], point["target_y"],
                           point["pan_us"], point["tilt_us"]], dtype=float)
        if (not np.isfinite(values).all() or not 0 <= values[0] < width
                or not 0 <= values[1] < height
                or np.any(values[2:] < PULSE_MIN) or np.any(values[2:] > PULSE_MAX)):
            raise ValueError(f"Invalid measurement in point {point.get('id', '?')}.")
        # A later alignment at the same coordinate supersedes its earlier attempt.
        chosen[tuple(values[:2])] = point
    selected = list(chosen.values())
    if len(selected) < 5:
        raise ValueError(f"Session {session_id} has {len(selected)} usable unique points; at least 5 are needed.")
    return session_id, selected


def boundary_holdout(calibration, samples, selected):
    """Predict an interior point from boundary points without using it in that fit."""
    hull_indices = cv2.convexHull(samples[:, :2].astype(np.float32), returnPoints=False).ravel().tolist()
    interior = [i for i in range(len(samples)) if i not in hull_indices]
    if len(hull_indices) < 4 or not interior:
        return None
    design = np.array([calibration.basis(x, y) for x, y in samples[:, :2]])
    boundary = design[hull_indices]
    if np.linalg.matrix_rank(boundary) < 3:
        return None
    matrix = np.linalg.lstsq(boundary, samples[hull_indices, 2:], rcond=None)[0]
    jacobian = matrix[1:].T
    if np.linalg.matrix_rank(jacobian) < 2 or np.linalg.cond(jacobian) > 30:
        return None
    center = (np.min(samples[:, :2], axis=0) + np.max(samples[:, :2], axis=0)) / 2
    index = min(interior, key=lambda i: np.linalg.norm(samples[i, :2] - center))
    predicted = design[index] @ matrix
    residual = predicted - samples[index, 2:]
    equivalent_pixels = residual @ np.linalg.inv(jacobian).T * [calibration.width - 1, calibration.height - 1]
    return {
        "boundary_point_ids": [selected[i].get("id", "?") for i in hull_indices],
        "held_out_point_id": selected[index].get("id", "?"),
        "target_px": samples[index, :2].tolist(),
        "predicted_pulses_us": predicted.tolist(),
        "recorded_pulses_us": samples[index, 2:].tolist(),
        "predicted_minus_recorded_us": residual.tolist(),
        "equivalent_error_px": float(np.linalg.norm(equivalent_pixels)),
        "note": "Boundary-only model prediction; not an independent physical laser measurement.",
    }


def fit_recorded_points(calibration, points, session_id=None, method="affine"):
    session_id, selected = select_session(points, calibration.width, calibration.height, session_id)
    fit_setup = None
    if calibration.setup is not None:
        for point in selected:
            try:
                recorded = CalibrationSetup.from_dict(point)
                recorded.require_fixed_plane()
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Point {point.get('id', '?')} has no valid fixed-plane mounting metadata. "
                                 "Record a new session with --distance-mm for the 140mm mount.") from exc
            if not calibration.setup.accepts(recorded):
                raise ValueError("Recorded mounting or target distance does not match the current setup.")
            if fit_setup is not None and (not fit_setup.same_mount(recorded)
                                         or fit_setup.target_distance_mm != recorded.target_distance_mm):
                raise ValueError("One calibration session cannot combine different target distances or mounts.")
            fit_setup = recorded
    samples = np.array([[p["target_x"], p["target_y"], p["pan_us"], p["tilt_us"]]
                        for p in selected], dtype=float)
    before = np.array([calibration.map(x, y) for x, y in samples[:, :2]])
    old_samples = calibration.samples
    calibration.samples = samples.tolist()
    try:
        affine_rms = calibration.fit(method=method, fit_setup=fit_setup)
    except ValueError:
        calibration.samples = old_samples
        raise
    saturated = [p.get("id", "?") for p in selected
                 if float(p["pan_us"]) in (PULSE_MIN, PULSE_MAX)
                 or float(p["tilt_us"]) in (PULSE_MIN, PULSE_MAX)]
    calibration.fit_info.update({
        "session_id": session_id,
        "point_ids": [p.get("id", "?") for p in selected],
        "pulse_limit_point_ids": saturated,
        "source": "recorded manual alignment",
        "calibration_context": fit_setup.to_dict() if fit_setup else None,
    })
    calibration.save()
    after = np.array([calibration.map(x, y) for x, y in samples[:, :2]])
    hull = cv2.convexHull(samples[:, :2].astype(np.float32)).reshape(-1, 2)
    residual_pixels = np.asarray(calibration.fit_info["affine_equivalent_residual_px"])
    residual_pulses = np.asarray(calibration.fit_info["affine_residual_us"])
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": session_id,
        "record_count": len(points), "selected_point_count": len(selected),
        "method": calibration.method,
        "calibration_context": fit_setup.to_dict() if fit_setup else None,
        "affine_equivalent_rms_px": affine_rms,
        "affine_max_equivalent_error_px": float(np.max(np.linalg.norm(residual_pixels, axis=1))),
        "affine_rms_pulse_error_us": np.sqrt(np.mean(residual_pulses ** 2, axis=0)).tolist(),
        "boundary_holdout": boundary_holdout(calibration, samples, selected),
        "measured_area_polygon_px": hull.tolist(),
        "auto_outside_measured_area": "shots paused" if calibration.method == "piecewise_linear" else "affine mapping",
        "pulse_limit_point_ids": saturated,
        "validation": "Training-point comparison only; check new physical targets before judging accuracy.",
        "points": [{
            "id": point.get("id", "?"),
            "target_px": sample[:2].tolist(), "recorded_pulses_us": sample[2:].tolist(),
            "previous_command_us": old.tolist(), "updated_command_us": new.tolist(),
            "updated_minus_recorded_us": (new - sample[2:]).tolist(),
        } for point, sample, old, new in zip(selected, samples, before, after)],
    }


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=directory / "calibration_points.csv")
    parser.add_argument("--calibration", type=Path, default=directory / "turret_calibration.json")
    parser.add_argument("--session", help="Session ID; defaults to the latest real session")
    parser.add_argument("--method", choices=("affine", "piecewise_linear", "auto"), default="piecewise_linear",
                        help="piecewise_linear (default): local barycentric fit, zero residual at each control point. affine: global linear model.")
    parser.add_argument("--setup-config", type=Path, default=directory / "mounting_config.json")
    parser.add_argument("--distance-mm", type=float, help="Optional expected camera-to-target-plane distance")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    try:
        setup = CalibrationSetup.load(args.setup_config)
        if args.distance_mm is not None:
            setup = setup.at_distance(args.distance_mm)
        points = read_points(args.csv)
        calibration = AimCalibration(args.calibration, args.width, args.height, setup=setup)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Calibration input error: {exc}\n")
    # Preserve the previous mapping/samples before replacing them with the chosen session.
    backup = args.calibration.with_name(args.calibration.stem + ".before_csv_fit.json")
    if args.calibration.exists() and not backup.exists():
        backup.write_bytes(args.calibration.read_bytes())
    try:
        report = fit_recorded_points(calibration, points, args.session, args.method)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Calibration not applied: {exc}\n")
    report_path = args.calibration.with_name("calibration_fit_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Applied {report['selected_point_count']} points from session {report['session_id']}")
    print(f"Method: {report['method']} | affine disagreement: {report['affine_equivalent_rms_px']:.2f}px RMS")
    print(f"Maximum training disagreement: {report['affine_max_equivalent_error_px']:.2f}px equivalent")
    if report["boundary_holdout"]:
        print(f"Boundary-only prediction check at {report['boundary_holdout']['target_px']}: "
              f"{report['boundary_holdout']['equivalent_error_px']:.2f}px equivalent (not physical accuracy)")
    for point in report["points"]:
        print(f"Target {point['target_px']} -> {point['updated_command_us']}us | saved {point['recorded_pulses_us']}us")
    if report["pulse_limit_point_ids"]:
        print("One or more measured points reach a servo pulse limit; physically recheck those targets.")
    print(f"AUTO outside measured area: {report['auto_outside_measured_area']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

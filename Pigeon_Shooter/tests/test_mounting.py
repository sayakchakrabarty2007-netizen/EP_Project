import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aiming import AimCalibration
from calibration_fit import fit_recorded_points
from mounting import CalibrationSetup
from nudge_calibration import NudgeCalibration


class MountingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "turret_calibration.json"
        self.setup = CalibrationSetup().at_distance(1000)

    def measurements(self, setup=None):
        setup = setup or self.setup
        records = []
        for index, (x, y) in enumerate([(80, 60), (560, 60), (80, 400), (560, 400), (320, 240)]):
            records.append({
                "id": str(index), "session_id": "fixed_plane_session",
                "frame_width": 640, "frame_height": 480,
                "target_x": x, "target_y": y,
                "pan_us": round(1780 - 1.2 * x), "tilt_us": round(1450 + 1.1 * y),
                "simulation": False, "status": "saved", "saved_reason": "save_command",
                "nudge_count": 5, **setup.to_dict(),
            })
        return records

    def test_140mm_metadata_does_not_add_a_second_pulse_offset(self):
        calibration = AimCalibration(self.path, 640, 480, setup=self.setup)
        report = fit_recorded_points(calibration, self.measurements())
        self.assertEqual(report["method"], "affine")
        self.assertEqual(report["calibration_context"]["laser_above_camera_mm"], 140)
        self.assertEqual(report["calibration_context"]["laser_right_of_camera_mm"], 0)
        for x, y in [(200, 180), (400, 300)]:
            np.testing.assert_allclose(calibration.map(x, y), [1780 - 1.2*x, 1450 + 1.1*y], atol=1)
        loaded = AimCalibration(self.path, 640, 480, setup=CalibrationSetup())
        self.assertEqual(loaded.fitted_setup.target_distance_mm, 1000)
        self.assertTrue(loaded.covers(320, 240))

    def test_95mm_mapping_is_ignored_and_archived_before_new_save(self):
        previous_setup = replace(self.setup, mount_id="old_mount", laser_above_camera_mm=95)
        previous = AimCalibration(self.path, 640, 480, setup=previous_setup)
        fit_recorded_points(previous, self.measurements(previous_setup))
        payload = self.path.read_bytes()
        current = AimCalibration(self.path, 640, 480, setup=self.setup)
        self.assertIsNone(current.matrix)
        self.assertEqual((current.pan_offset_us, current.tilt_offset_us), (0, 0))
        self.assertFalse(current.covers(320, 240))
        self.assertEqual(self.path.read_bytes(), payload)
        current.reset()
        backup = self.path.with_name("turret_calibration.before_mount_change.json")
        self.assertEqual(backup.read_bytes(), payload)

    def test_legacy_mapping_without_geometry_is_not_used(self):
        old = AimCalibration(self.path, 640, 480)
        old.samples = [[p["target_x"], p["target_y"], p["pan_us"], p["tilt_us"]]
                       for p in self.measurements()]
        old.fit()
        current = AimCalibration(self.path, 640, 480, setup=self.setup)
        self.assertIsNone(current.matrix)
        self.assertEqual(current.samples, [])
        self.assertFalse(current.covers(320, 240))

    def test_mapping_for_another_target_plane_is_not_used(self):
        calibration = AimCalibration(self.path, 640, 480, setup=self.setup)
        fit_recorded_points(calibration, self.measurements())
        other_plane = AimCalibration(self.path, 640, 480, setup=self.setup.at_distance(1500))
        self.assertIsNone(other_plane.matrix)
        self.assertFalse(other_plane.covers(320, 240))

    def test_missing_or_mixed_depth_metadata_cannot_be_fitted(self):
        calibration = AimCalibration(self.path, 640, 480, setup=CalibrationSetup())
        unknown = self.measurements(CalibrationSetup())
        with self.assertRaisesRegex(ValueError, "fixed-plane mounting metadata"):
            fit_recorded_points(calibration, unknown)
        missing = self.measurements()
        for point in missing:
            for key in self.setup.to_dict():
                point.pop(key)
        with self.assertRaisesRegex(ValueError, "fixed-plane mounting metadata"):
            fit_recorded_points(calibration, missing)
        mixed = self.measurements()
        mixed[-1]["target_distance_mm"] = 1500
        with self.assertRaisesRegex(ValueError, "different target distances"):
            fit_recorded_points(calibration, mixed)
        self.assertIsNone(calibration.matrix)

    def test_click_and_nudge_log_includes_mount_and_plane_in_json_and_csv(self):
        calibration = AimCalibration(self.path, 640, 480, setup=self.setup)
        session = NudgeCalibration(calibration)
        session.select(320, 240)
        session.nudge("s")
        session.finish("exit")
        point = json.loads(session.json_path.read_text(encoding="utf-8"))["points"][-1]
        self.assertEqual(point["target_geometry"], "fixed_plane")
        self.assertEqual(point["laser_above_camera_mm"], 140)
        self.assertEqual(point["target_distance_mm"], 1000)
        row = list(csv.DictReader(io.StringIO(session.csv_path.read_text(encoding="utf-8"))))[-1]
        self.assertEqual(row["mount_id"], self.setup.mount_id)
        self.assertEqual(float(row["target_distance_mm"]), 1000)

    def test_unknown_distance_allows_logging_but_not_fitting_or_auto_aiming(self):
        calibration = AimCalibration(self.path, 640, 480, setup=CalibrationSetup())
        session = NudgeCalibration(calibration)
        session.select(320, 240)
        session.nudge("s")
        session.finish("exit")
        self.assertTrue(session.json_path.exists())
        self.assertIsNone(session.points[0]["target_distance_mm"])
        self.assertFalse(calibration.covers(320, 240))
        calibration.samples = [[p["target_x"], p["target_y"], p["pan_us"], p["tilt_us"]]
                               for p in self.measurements()]
        with self.assertRaisesRegex(ValueError, "Target distance is unknown"):
            calibration.fit()

    def test_distance_must_be_positive_and_finite(self):
        for distance in (0, -100, float("nan"), float("inf")):
            with self.subTest(distance=distance), self.assertRaises(ValueError):
                CalibrationSetup().at_distance(distance)

    def test_mounted_application_supports_piecewise_linear(self):
        calibration = AimCalibration(self.path, 640, 480, setup=self.setup)
        report = fit_recorded_points(calibration, self.measurements(), method="piecewise_linear")
        self.assertEqual(calibration.method, "piecewise_linear")
        self.assertIsNotNone(calibration.matrix)

    def test_recorded_1200mm_corners_and_center_fit_with_separate_holdout(self):
        setup = self.setup.at_distance(1200)
        samples = [(210, 219, 1518, 1618), (484, 205, 1171, 1616),
                   (213, 436, 1513, 1872), (507, 464, 1124, 1892),
                   (357, 329, 1332, 1765)]
        records = [{
            "id": str(index), "session_id": "1200mm_corners_center",
            "frame_width": 640, "frame_height": 480,
            "target_x": x, "target_y": y, "pan_us": pan, "tilt_us": tilt,
            "simulation": False, "status": "saved", "saved_reason": "save_command",
            "nudge_count": 100, **setup.to_dict(),
        } for index, (x, y, pan, tilt) in enumerate(samples)]
        # A reset at another coordinate must not quietly count as an aligned sixth point.
        reset = dict(records[0], id="reset_attempt", target_x=100, target_y=100,
                     pan_us=1502, tilt_us=1622, saved_reason="reset")
        calibration = AimCalibration(self.path, 640, 480, setup=setup)
        report = fit_recorded_points(calibration, [reset] + records)
        self.assertEqual(report["selected_point_count"], 5)
        self.assertNotIn("reset_attempt", calibration.fit_info["point_ids"])
        self.assertAlmostEqual(report["affine_equivalent_rms_px"], 8.713632264, places=6)
        self.assertAlmostEqual(report["affine_max_equivalent_error_px"], 13.252523986, places=6)
        held_out = report["boundary_holdout"]
        self.assertEqual(held_out["held_out_point_id"], "4")
        self.assertNotIn("4", held_out["boundary_point_ids"])
        self.assertAlmostEqual(held_out["equivalent_error_px"], 16.557878607, places=6)
        self.assertEqual(calibration.map(357, 329), (1328, 1751))
        loaded = AimCalibration(self.path, 640, 480, setup=CalibrationSetup())
        self.assertEqual(loaded.fitted_setup.target_distance_mm, 1200)
        self.assertEqual(loaded.map(357, 329), (1328, 1751))
        self.assertTrue(loaded.covers(357, 329))


if __name__ == "__main__":
    unittest.main()

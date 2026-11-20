import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aiming import AimCalibration
from calibration_fit import fit_recorded_points, select_session


def recorded_points():
    # Actual five-point session: retain this regression for the previous mixed-session bug.
    latest = [(365, 212, 626, 1034), (407, 360, 688, 1193),
              (47, 300, 935, 897), (467, 88, 600, 999), (222, 218, 768, 959)]
    previous = [(239, 291, 1215, 1548), (239, 291, 881, 1016), (417, 255, 1016, 1254)]
    points = []
    for index, (x, y, pan, tilt) in enumerate(previous + latest):
        points.append({
            "id": str(index), "session_id": "old" if index < 3 else "latest",
            "frame_width": 640, "frame_height": 480,
            "target_x": x, "target_y": y, "pan_us": pan, "tilt_us": tilt,
            "simulation": False, "status": "saved", "saved_reason": "save_command",
            "nudge_count": 0 if index == 0 else 600,
        })
    return points


class RecordedCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "turret_calibration.json"
        self.calibration = AimCalibration(self.path, 640, 480)

    def test_latest_five_are_applied_without_old_session_or_double_offsets(self):
        points = recorded_points()
        untouched = copy.deepcopy(points)
        self.calibration.pan_offset_us = -366
        self.calibration.tilt_offset_us = -12
        report = fit_recorded_points(self.calibration, points, method="auto")
        self.assertEqual(points, untouched)
        self.assertEqual(report["selected_point_count"], 5)
        self.assertEqual(report["session_id"], "latest")
        self.assertEqual(report["method"], "piecewise_linear")
        self.assertAlmostEqual(report["affine_equivalent_rms_px"], 37.8490231, places=5)
        self.assertEqual(report["pulse_limit_point_ids"], ["6"])
        self.assertEqual((self.calibration.pan_offset_us, self.calibration.tilt_offset_us), (0, 0))
        for point in points[3:]:
            self.assertEqual(self.calibration.map(point["target_x"], point["target_y"]),
                             (point["pan_us"], point["tilt_us"]))
        loaded = AimCalibration(self.path, 640, 480)
        self.assertEqual(loaded.method, "piecewise_linear")
        self.assertEqual(len(loaded.samples), 5)
        self.assertEqual(loaded.map(365, 212), (626, 1034))
        self.assertFalse(loaded.covers(0, 0))

    def test_local_interpolation_inside_measured_triangle(self):
        fit_recorded_points(self.calibration, recorded_points(), method="auto")
        indices = list(self.calibration.triangles[0])
        samples = self.calibration.control_points[indices]
        weights = np.array([0.2, 0.3, 0.5])
        x, y = weights @ samples[:, :2]
        expected = weights @ samples[:, 2:]
        self.assertTrue(self.calibration.covers(x, y))
        np.testing.assert_allclose(self.calibration.map(x, y), expected, atol=0.51)
        self.assertFalse(self.calibration.covers(639, 479))

    def test_skinny_boundary_region_is_not_missing_from_local_map(self):
        fit_recorded_points(self.calibration, recorded_points(), method="auto")
        # The x=222 point is only a few pixels inside the long left/top hull edge.
        # Every convex combination of the three hull vertices must still be covered.
        hull = np.array([[407, 360], [47, 300], [467, 88]], dtype=float)
        for a in np.linspace(0, 1, 11):
            for b in np.linspace(0, 1 - a, 11):
                point = np.array([a, b, 1 - a - b]) @ hull
                self.assertTrue(self.calibration.covers(*point), point.tolist())

    def test_insufficient_new_session_is_not_silently_mixed_with_old_points(self):
        with self.assertRaisesRegex(ValueError, "4 usable unique points"):
            select_session(recorded_points()[:-1], 640, 480)

    def test_affine_only_does_not_hide_measured_disagreement(self):
        self.calibration.samples = [[100, 100, 1500, 1500]]
        with self.assertRaisesRegex(ValueError, "Fit error"):
            fit_recorded_points(self.calibration, recorded_points(), method="affine")
        self.assertIsNone(self.calibration.matrix)
        self.assertEqual(len(self.calibration.samples), 1)

    def test_later_same_coordinate_supersedes_unadjusted_accidental_click(self):
        points = recorded_points()[3:]
        duplicate = dict(points[0], nudge_count=0, saved_reason="next_click", pan_us=1500)
        session, chosen = select_session([duplicate] + points, 640, 480)
        self.assertEqual(session, "latest")
        self.assertEqual(len(chosen), 5)
        self.assertEqual(chosen[0]["pan_us"], 626)


if __name__ == "__main__":
    unittest.main()

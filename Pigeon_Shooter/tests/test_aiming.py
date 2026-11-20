import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from aiming import AimCalibration, ShapeDetector, valid_box


class BoxDetectionTests(unittest.TestCase):
    def test_box_at_top_of_camera_is_not_rejected(self):
        self.assertTrue(valid_box((180, 5, 300, 100), 640, 480))
        self.assertFalse(valid_box((0, 0, 640, 480), 640, 480))

    def test_stationary_boxes_of_different_colors_without_click_lock(self):
        # Regression: the old motion fallback could never acquire a stationary box.
        for color in [(35, 80, 150), (255, 255, 255), (0, 0, 0),
                      (0, 0, 255), (255, 0, 0), (0, 255, 0), (0, 204, 0)]:
            with self.subTest(color=color):
                detector = ShapeDetector()
                frame = np.full((480, 640, 3), 120, dtype=np.uint8)
                cv2.rectangle(frame, (180, 15), (340, 135), color, -1)
                self.assertEqual(detector.detect(frame), [])
                self.assertEqual(detector.detect(frame), [])
                boxes = detector.detect(frame)
                self.assertTrue(any(abs((b[0] + b[2]) / 2 - 260) < 5
                                    and abs((b[1] + b[3]) / 2 - 75) < 5 for b in boxes))

    def test_missing_shape_resets_temporal_confirmation(self):
        detector = ShapeDetector()
        empty = np.full((480, 640, 3), 120, dtype=np.uint8)
        frame = empty.copy()
        cv2.rectangle(frame, (180, 130), (340, 250), (0, 0, 0), -1)
        for _ in range(3):
            boxes = detector.detect(frame)
        self.assertTrue(boxes)
        self.assertEqual(detector.detect(empty), [])
        self.assertEqual(detector.detect(frame), [])


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "turret_calibration.json"
        self.calibration = AimCalibration(self.path, 640, 480)

    def test_measured_affine_corrects_offset_separate_gains_and_cross_axis(self):
        # Synthetic rig with known rotation, different pan/tilt spans, and zero offsets.
        matrix = np.array([[1540, 1460], [-740, 45], [35, 510]], dtype=float)
        for y in (60, 240, 420):
            for x in (70, 320, 570):
                pulses = np.rint(self.calibration.basis(x, y) @ matrix).astype(int)
                self.calibration.add_sample(x, y, *pulses)
        rms = self.calibration.fit()
        self.assertLess(rms, 1.0)
        # Check points that were not included in the fit.
        for x, y in [(120, 180), (490, 360), (400, 80)]:
            expected = self.calibration.basis(x, y) @ matrix
            np.testing.assert_allclose(self.calibration.map(x, y), expected, atol=1.0)
        loaded = AimCalibration(self.path, 640, 480)
        self.assertEqual(loaded.map(120, 180), self.calibration.map(120, 180))

    def test_collinear_or_clustered_samples_cannot_replace_mapping(self):
        for x in (100, 200, 300, 400, 500):
            self.calibration.add_sample(x, 240, 1800 - x, 1500)
        with self.assertRaisesRegex(ValueError, "clustered/collinear"):
            self.calibration.fit()
        self.assertIsNone(self.calibration.matrix)

    def test_bad_measurements_are_not_silently_accepted(self):
        for x, y, pan, tilt in [(60, 60, 1750, 1250), (570, 60, 1200, 1200),
                                 (60, 420, 1800, 1700), (570, 420, 1200, 1800),
                                 (320, 240, 2000, 2000)]:
            self.calibration.add_sample(x, y, pan, tilt)
        with self.assertRaisesRegex(ValueError, "Fit error"):
            self.calibration.fit()
        self.assertIsNone(self.calibration.matrix)

    def test_legacy_offsets_and_pulse_limits(self):
        self.path.write_text(json.dumps({"pan_offset_us": 18, "tilt_offset_us": -12,
                                         "span_scale": 1.0}), encoding="utf-8")
        calibration = AimCalibration(self.path, 640, 480)
        self.assertEqual(calibration.map(319.5, 239.5), (1518, 1488))
        calibration.pan_offset_us = 5000
        calibration.tilt_offset_us = -5000
        self.assertEqual(calibration.map(-100, 1000), (2400, 600))

    def test_resolution_change_does_not_apply_old_measured_mapping(self):
        self.calibration.matrix = np.array([[1500, 1500], [-640, 0], [0, 560]])
        self.calibration.save()
        changed = AimCalibration(self.path, 1280, 720)
        self.assertIsNone(changed.matrix)
        self.assertEqual(changed.samples, [])

    def test_invalid_saved_values_fall_back_to_finite_defaults(self):
        self.path.write_text('{"pan_offset_us": "invalid"}', encoding="utf-8")
        calibration = AimCalibration(self.path, 640, 480)
        self.assertEqual(calibration.map(319.5, 239.5), (1500, 1500))


if __name__ == "__main__":
    unittest.main()

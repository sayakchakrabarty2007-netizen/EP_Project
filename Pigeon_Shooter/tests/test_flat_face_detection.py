import unittest

import cv2
import numpy as np

from flat_face_detection import FlatFaceDetector
from box_detection import BoxTargetSelector


class FlatFaceTests(unittest.TestCase):
    def setUp(self):
        self.background = np.full((480, 640, 3), 95, np.uint8)
        # Persistent bright screen and rectangular room objects.
        cv2.rectangle(self.background, (10, 10), (180, 120), (220, 220, 220), -1)
        cv2.rectangle(self.background, (450, 200), (600, 400), (60, 90, 130), -1)
        self.detector = FlatFaceDetector()

    def test_no_reference_means_no_geometry_target(self):
        frame = self.background.copy()
        cv2.rectangle(frame, (220, 200), (380, 280), (20, 240, 200), -1)
        self.assertEqual(self.detector.detect(frame), [])

    def test_existing_rectangles_and_global_brightness_are_rejected(self):
        self.detector.capture(self.background)
        self.assertEqual(self.detector.detect(self.background), [])
        self.assertEqual(self.detector.detect(cv2.add(self.background, np.full_like(self.background, 15))), [])

    def test_plain_rotated_face_of_different_colors_is_detected(self):
        self.detector.capture(self.background)
        for color in [(30, 220, 190), (210, 210, 210), (10, 10, 10),
                      (35, 80, 150), (0, 0, 230), (240, 0, 0)]:
            with self.subTest(color=color):
                frame = self.background.copy()
                polygon = cv2.boxPoints(((300, 245), (145, 65), 22)).astype(np.int32)
                cv2.fillConvexPoly(frame, polygon, color)
                faces = self.detector.detect(frame)
                self.assertTrue(faces)
                self.assertEqual(faces[0].source, "FLAT-FACE")
                self.assertLess(np.linalg.norm(np.array(faces[0].center) - [300, 245]), 5)

    def test_round_object_and_irregular_foreground_are_rejected(self):
        self.detector.capture(self.background)
        frame = self.background.copy()
        cv2.circle(frame, (300, 245), 65, (30, 220, 190), -1)
        self.assertEqual(self.detector.detect(frame), [])

    def test_removing_target_returns_to_no_detections(self):
        self.detector.capture(self.background)
        frame = self.background.copy()
        cv2.rectangle(frame, (230, 210), (380, 280), (30, 220, 190), -1)
        self.assertTrue(self.detector.detect(frame))
        self.assertEqual(self.detector.detect(self.background), [])

    def test_five_observations_required_before_face_target(self):
        self.detector.capture(self.background)
        frame = self.background.copy()
        cv2.rectangle(frame, (230, 210), (380, 280), (30, 220, 190), -1)
        selector = BoxTargetSelector(640, 480, confirm_frames=5, confirm_seconds=0.35)
        for i in range(5):
            target = selector.update(self.detector.detect(frame), i * 0.1, 0.70)
            if i < 4:
                self.assertIsNone(target)
        self.assertIsNotNone(target)
        self.assertEqual(target.candidate()[-1], "FLAT-FACE")
        self.assertIsNone(selector.update(self.detector.detect(self.background), 0.5, 0.70))

    def test_capturing_target_as_background_does_not_detect_that_target(self):
        frame = self.background.copy()
        cv2.rectangle(frame, (230, 210), (380, 280), (30, 220, 190), -1)
        self.detector.capture(frame)
        self.assertEqual(self.detector.detect(frame), [])


if __name__ == "__main__":
    unittest.main()

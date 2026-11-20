import unittest

from box_detection import BOX_CLASSES, BoxTargetSelector, Detection


def box(x=180, y=100, confidence=0.8, class_id=0):
    return Detection((x, y, x + 120, y + 100), confidence, class_id)


class BoxDetectionTests(unittest.TestCase):
    def setUp(self):
        self.selector = BoxTargetSelector(640, 480)

    def confirm(self, detections, start=0.0):
        for i in range(4):
            result = self.selector.update(detections, start + i * 0.1)
        return result

    def test_high_confidence_non_box_classes_are_never_targets(self):
        negatives = [box(class_id=len(BOX_CLASSES) + i, confidence=0.99) for i in range(5)]
        self.assertIsNone(self.confirm(negatives))
        self.assertEqual(self.selector.counts["non_box"], 5)
        self.assertEqual(self.selector.tracks, [])

    def test_old_ten_percent_candidates_are_rejected(self):
        self.assertIsNone(self.confirm([box(confidence=0.10)]))
        self.assertEqual(self.selector.counts["confidence"], 1)

    def test_flash_and_random_positions_do_not_acquire(self):
        self.assertIsNone(self.selector.update([box()], 0))
        self.assertIsNone(self.selector.update([], 0.1))
        for i, (x, y) in enumerate([(10, 10), (480, 300), (200, 240), (440, 20)]):
            self.assertIsNone(self.selector.update([box(x, y)], 0.2 + i * 0.1))

    def test_duplicate_prompts_do_not_count_as_multiple_frames(self):
        duplicates = [box(class_id=i % len(BOX_CLASSES)) for i in range(20)]
        self.assertIsNone(self.selector.update(duplicates, 0))
        self.assertEqual(len(self.selector.tracks), 1)
        self.assertEqual(self.selector.tracks[0].streak, 1)
        self.assertEqual(self.selector.counts["duplicates"], 19)
        self.assertIsNone(self.selector.update(duplicates, 0.1))
        self.assertIsNone(self.selector.update(duplicates, 0.2))
        self.assertIsNotNone(self.selector.update(duplicates, 0.3))

    def test_confirmation_requires_elapsed_time_as_well_as_frames(self):
        for i in range(10):
            self.assertIsNone(self.selector.update([box()], i * 0.001))
        self.assertIsNotNone(self.selector.update([box()], 0.21))

    def test_stable_box_at_top_of_image_is_valid(self):
        result = self.confirm([box(y=5)])
        self.assertIsNotNone(result)
        self.assertEqual(result.center, (240, 55))

    def test_largest_wall_and_tiny_blobs_are_not_targets(self):
        invalid = [Detection((0, 0, 640, 480), 0.99, 0),
                   Detection((10, 10, 20, 20), 0.99, 0),
                   Detection((10, 10, 30, 300), 0.99, 0)]
        self.assertIsNone(self.confirm(invalid))
        self.assertEqual(self.selector.counts["geometry"], 3)

    def test_active_target_does_not_jump_when_other_confidence_increases(self):
        a, b = box(40, 100, 0.9), box(400, 100, 0.7)
        self.assertEqual(self.confirm([a, b]).center, a.center)
        selected = self.selector.update([box(40, 100, 0.4), box(400, 100, 0.99)], 0.4)
        self.assertEqual(selected.center, a.center)
        self.assertTrue(self.selector.select_at(*b.center))
        self.assertEqual(self.selector.target.center, b.center)
        self.assertTrue(self.selector.selected_manually)

    def test_click_on_unconfirmed_patch_cannot_bypass_ai(self):
        self.selector.update([box()], 0)
        self.assertFalse(self.selector.select_at(240, 150))
        self.assertFalse(self.selector.select_at(10, 10))
        self.assertIsNone(self.selector.target)

    def test_missing_frame_stops_target_but_brief_gap_can_reuse_recent_votes(self):
        self.assertIsNotNone(self.confirm([box()]))
        self.assertIsNone(self.selector.update([], 0.4))
        self.assertIsNotNone(self.selector.update([box()], 0.5))

    def test_no_immediate_switch_to_second_box_on_single_missed_frame(self):
        a, b = box(40, 100, 0.9), box(400, 100, 0.7)
        self.confirm([a, b])
        self.assertIsNone(self.selector.update([b], 0.4))
        self.assertIsNone(self.selector.update([b], 0.6))
        self.assertEqual(self.selector.update([b], 0.9).center, b.center)

    def test_ignored_background_cannot_acquire_but_new_distant_box_can(self):
        ignored = [box().center]
        for i in range(4):
            result = self.selector.update([box(), box(420, 300)], i * 0.1, ignored_centers=ignored)
        self.assertEqual(result.center, box(420, 300).center)
        self.assertEqual(self.selector.counts["ignored"], 1)

    def test_modest_but_consistent_box_score_can_acquire(self):
        result = self.confirm([box(confidence=0.18)])
        self.assertIsNotNone(result)
        self.assertEqual(result.confidence, 0.18)

    def test_repeated_detections_can_confirm_despite_two_interleaved_misses(self):
        sequence = [[box()], [], [box()], [box()], [], [box()]]
        for index, detections in enumerate(sequence):
            result = self.selector.update(detections, index * 0.1)
            if index < 5:
                self.assertIsNone(result)
        self.assertIsNotNone(result)

    def test_longer_missing_run_still_requires_fresh_evidence(self):
        self.confirm([box()])
        for time in (0.4, 0.5, 0.6):
            self.assertIsNone(self.selector.update([], time))
        for time in (0.7, 0.8, 0.9):
            self.assertIsNone(self.selector.update([box()], time))
        self.assertIsNotNone(self.selector.update([box()], 1.0))

    def test_front_face_and_whole_box_sizes_can_share_one_track(self):
        front = Detection((210, 125, 270, 175), 0.18, 0)
        for index, detection in enumerate([box(confidence=0.18), front, box(confidence=0.18), front]):
            result = self.selector.update([detection], index * 0.1)
        self.assertIsNotNone(result)
        self.assertEqual(len(self.selector.tracks), 1)

    def test_small_visible_box_is_not_rejected_as_blob(self):
        small = Detection((300, 200, 320, 220), 0.18, 0)
        self.assertIsNotNone(self.confirm([small]))

    def test_slow_camera_can_still_accumulate_confirmation(self):
        for index in range(4):
            result = self.selector.update([box(confidence=0.18)], index * 0.5)
        self.assertIsNotNone(result)

    def test_diagnostics_show_below_threshold_boxes_and_competing_class(self):
        hand = box(confidence=0.78, class_id=len(BOX_CLASSES) + 1)
        self.selector.update([box(confidence=0.13), hand], 0)
        self.assertIn("best box=13%", self.selector.diagnostics())
        self.assertIn("threshold=15%", self.selector.diagnostics())
        self.assertIn("top=hand 78%", self.selector.diagnostics())
        self.assertEqual(self.selector.counts["confidence"], 1)
        self.assertIsNone(self.selector.target)


if __name__ == "__main__":
    unittest.main()

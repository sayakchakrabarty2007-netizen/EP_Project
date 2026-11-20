import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import sys

from aiming import AimCalibration
from nudge_calibration import NudgeCalibration


class NudgeCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.calibration = AimCalibration(Path(self.directory.name) / "turret_calibration.json", 640, 480)
        self.session = NudgeCalibration(self.calibration)

    def test_next_left_click_saves_previous_and_resets_local_offsets(self):
        self.session.select(320, 240)
        baseline = self.session.pulses
        for key in "wwa":
            self.session.nudge(key)
        previous = self.session.select(100, 100)
        self.assertEqual(previous["pan_offset_us"], 2)
        self.assertEqual(previous["tilt_offset_us"], -4)
        self.assertEqual(self.calibration.samples, [[320.0, 240.0, baseline[0] + 2, baseline[1] - 4]])
        self.assertEqual(self.session.active["pan_offset_us"], 0)
        self.assertEqual(self.session.active["tilt_offset_us"], 0)
        self.assertEqual((self.calibration.pan_offset_us, self.calibration.tilt_offset_us), (0, 0))
        self.session.nudge("d")
        self.session.finish("exit")
        rows = list(csv.DictReader(io.StringIO(self.session.csv_path.read_text(encoding="utf-8"))))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["saved_reason"], "next_click")
        self.assertEqual(rows[1]["saved_reason"], "exit")
        self.assertEqual(rows[1]["pan_offset_us"], "-2")
        self.assertTrue(all(row["status"] == "saved" for row in rows))
        self.assertIsNone(self.session.finish("exit"))
        self.assertEqual(len(self.calibration.samples), 2)

    def test_click_and_every_nudge_are_persisted_before_exit(self):
        self.session.select(200, 100)
        self.session.nudge("s")
        on_disk = json.loads(self.session.json_path.read_text(encoding="utf-8"))["points"]
        self.assertEqual(on_disk[0]["status"], "adjusting")
        self.assertEqual(on_disk[0]["tilt_offset_us"], 2)
        # A new run retains even an interrupted run's unfinished point.
        new_session = NudgeCalibration(self.calibration)
        new_session.select(400, 300)
        self.assertEqual(len(new_session.points), 2)
        self.assertNotEqual(new_session.points[0]["session_id"], new_session.points[1]["session_id"])

    def test_saturation_records_actual_offset_instead_of_requested_steps(self):
        self.calibration.pan_offset_us = 1000
        self.session.select(100, 100)
        self.assertEqual(self.session.pulses[0], 2400)
        self.session.nudge("a")
        self.assertEqual(self.session.active["pan_offset_us"], 0)
        self.session.nudge("d")
        self.assertEqual(self.session.active["pan_offset_us"], -2)

    def test_simulation_points_are_logged_but_not_used_as_real_measurements(self):
        self.session.select(200, 100, simulation=True)
        self.session.nudge("w")
        point = self.session.finish("exit")
        self.assertFalse(point["used_for_fit"])
        self.assertEqual(self.calibration.samples, [])
        self.assertTrue(self.session.csv_path.exists())

    def test_locked_csv_does_not_interrupt_json_saving_or_point_completion(self):
        self.session.select(200, 100)
        output = io.StringIO()
        with patch.object(self.session, "write_csv", side_effect=PermissionError("CSV is open")) as export:
            with patch("nudge_calibration.time.monotonic", return_value=10), redirect_stdout(output):
                self.session.nudge("s")
                self.session.nudge("s")
                self.session.finish("exit")
                self.session.retry_csv_export()
            self.assertEqual(export.call_count, 1)  # Failed exports are rate-limited.
        self.assertEqual(output.getvalue().count("[CSV PENDING]"), 1)
        self.assertTrue(self.session.csv_export_pending)
        point = json.loads(self.session.json_path.read_text(encoding="utf-8"))["points"][-1]
        self.assertEqual(point["tilt_offset_us"], 4)
        self.assertEqual(point["status"], "saved")
        self.assertTrue(self.session.retry_csv_export(force=True))
        self.assertFalse(self.session.csv_export_pending)
        rows = list(csv.DictReader(io.StringIO(self.session.csv_path.read_text(encoding="utf-8"))))
        self.assertEqual(rows[-1]["tilt_offset_us"], "4")

    @unittest.skipUnless(sys.platform == "win32", "Windows file sharing regression")
    def test_real_windows_spreadsheet_style_lock_and_recovery(self):
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                      wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        self.session.select(200, 100)
        handle = kernel.CreateFileW(str(self.session.csv_path), 0x80000000, 1, None, 3, 0, None)
        self.assertNotEqual(handle, ctypes.c_void_p(-1).value, ctypes.get_last_error())
        try:
            with redirect_stdout(io.StringIO()):
                self.session.nudge("s")
                self.session.finish("exit")
            self.assertTrue(self.session.csv_export_pending)
            saved = json.loads(self.session.json_path.read_text(encoding="utf-8"))["points"][-1]
            self.assertEqual(saved["tilt_offset_us"], 2)
        finally:
            kernel.CloseHandle(handle)
        with redirect_stdout(io.StringIO()):
            self.assertTrue(self.session.retry_csv_export(force=True))
        self.assertFalse(self.session.csv_export_pending)

    def test_primary_json_errors_are_not_silently_treated_as_saved(self):
        self.session.select(200, 100)
        original = Path.replace

        def replace(path, target):
            if Path(target) == self.session.json_path:
                raise PermissionError("JSON is not writable")
            return original(path, target)

        with patch.object(Path, "replace", new=replace), self.assertRaises(PermissionError):
            self.session.nudge("s")


if __name__ == "__main__":
    unittest.main()

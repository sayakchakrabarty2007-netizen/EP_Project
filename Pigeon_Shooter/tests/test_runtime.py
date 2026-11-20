"""Exercise the live loop with synthetic frames and fake hardware, without opening ports."""

from contextlib import ExitStack, redirect_stdout, redirect_stderr
import io
import csv
import json
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aiming import AimCalibration
from controls import ControlInput, parse_terminal_line
from box_detection import BOX_CLASSES


class RuntimeTests(unittest.TestCase):
    def test_detection_lock_calibration_measurement_and_controls(self):
        self.exercise_runtime()

    def test_calibration_start_skips_yolo_and_saves_on_quit(self):
        self.exercise_runtime(start_calibration=True)

    def test_window_close_saves_last_adjusted_point(self):
        self.exercise_runtime(start_calibration=True, stop_kind="close")

    def test_ctrl_c_saves_last_adjusted_point(self):
        self.exercise_runtime(start_calibration=True, stop_kind="interrupt")

    def test_legacy_map_does_not_shoot_for_new_mounting(self):
        self.exercise_runtime(local_map=True)

    def test_locked_csv_does_not_stop_controls_or_final_point_save(self):
        self.exercise_runtime(start_calibration=True, csv_locked=True)

    def test_unexpected_error_keeps_active_point_unconfirmed(self):
        self.exercise_runtime(start_calibration=True, stop_kind="error")

    def test_shape_preview_without_ai_box_never_aims_or_requests_shots(self):
        self.exercise_runtime(detector_case="shape_only")

    def test_strong_non_box_prediction_never_aims_or_requests_shots(self):
        self.exercise_runtime(detector_case="non_box")

    def test_weak_box_prediction_never_aims_or_requests_shots(self):
        self.exercise_runtime(detector_case="weak_box", debug_detection=True)

    def test_consistent_eighteen_percent_box_is_acquired(self):
        self.exercise_runtime(detector_case="modest_box")

    def test_new_flat_face_is_acquired_after_clean_background_capture(self):
        self.exercise_runtime(detector_case="flat_face")

    def test_preview_does_not_open_serial_or_send_commands(self):
        self.exercise_runtime(start_calibration=True, preview=True)

    def exercise_runtime(self, start_calibration=False, stop_kind="quit", local_map=False, csv_locked=False,
                         detector_case="box", debug_detection=False, preview=False):
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        if detector_case != "flat_face":
            cv2.rectangle(frame, (180, 5), (300, 100), (0, 0, 255), -1)
        clock = SimpleNamespace(now=10.0)
        camera = SimpleNamespace(
            isOpened=lambda: True, read=lambda: (True, frame.copy()),
            set=lambda *args: True,
            get=lambda prop: 640 if prop == cv2.CAP_PROP_FRAME_WIDTH else 480,
            release=lambda: None,
        )

        class FakeSerial:
            is_open = True

            def __init__(self):
                self.commands = []
                self.rx = b""

            @property
            def in_waiting(self):
                return len(self.rx)

            def write(self, command):
                self.commands.append(command)
                if b"S1\n" in command:
                    pan, tail = command.decode()[1:].split("T")
                    tilt = tail.split("S")[0]
                    self.rx += f"FIRE {pan} {tilt}\n".encode()
                return len(command)

            def read(self, count):
                result, self.rx = self.rx[:count], self.rx[count:]
                return result

            def reset_input_buffer(self):
                self.rx = b""

            def reset_output_buffer(self):
                pass

            def close(self):
                self.is_open = False

        serial = FakeSerial()
        box = SimpleNamespace(xyxy=np.array([[180, 5, 300, 100]]), conf=np.array([0.8]), cls=np.array([0]))
        if detector_case == "weak_box":
            box.conf = np.array([0.12])
        elif detector_case == "modest_box":
            box.conf = np.array([0.18])
        elif detector_case == "non_box":
            box.cls = np.array([len(BOX_CLASSES)])
        predictions = [] if detector_case in ("shape_only", "flat_face") else [box]
        model = SimpleNamespace(to=lambda device: None, set_classes=lambda classes: None,
                                predict=lambda *args, **kwargs: [SimpleNamespace(boxes=predictions)])
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        callbacks, measurements, rendered_text, selected_modes = {}, [], [], []
        selected_centers = []
        model_loaded = []
        auto_shots_seen = []
        initial_samples = 5 if not start_calibration and not local_map else 0
        window = SimpleNamespace(visible=True)
        # Each action occurs after one frame. Clock advances without real waiting.
        initial_actions = [] if start_calibration else [
            None, None, None, None,
            ("click", cv2.EVENT_LBUTTONDOWN, 240, 60),
            None,
            ("click", cv2.EVENT_RBUTTONDOWN, 240, 60),
            None, None, None, None,
            "K",
        ]
        if detector_case == "flat_face":
            initial_actions = ["b", ("introduce_face",), None, None, None, None, None, None, "K"]
        actions = iter(initial_actions + [
            ("click", cv2.EVENT_LBUTTONDOWN, 320, 240), "W", "w", "a",
            ("click", cv2.EVENT_LBUTTONDOWN, 120, 100),
            ("terminal", "d 3"), None, None, "s", ("stop", stop_kind),
        ])

        def wait_key(delay):
            model_loaded.append(callbacks["mouse"].__globals__["model"] is not None)
            if not callbacks["mouse"].__globals__["calibration_mode"]:
                auto_shots_seen.append(any(b"S1\n" in command for command in serial.commands))
            chosen = callbacks["mouse"].__globals__.get("chosen")
            if chosen is not None:
                selected_modes.append(chosen[-1])
                selected_centers.append(chosen[1:3])
            clock.now += 0.10
            action = next(actions, "q")
            if isinstance(action, tuple):
                if action[0] == "introduce_face":
                    cv2.rectangle(frame, (220, 200), (380, 270), (25, 220, 180), -1)
                    return 255
                if action[0] == "terminal":
                    for key in parse_terminal_line(action[1]):
                        callbacks["mouse"].__globals__["controls"].enqueue(key, "terminal")
                    return 255
                if action[0] == "stop":
                    if action[1] == "error":
                        error = RuntimeError("simulated failure between nudge and send")
                        callbacks["mouse"].__globals__["handle_unhandled_exception"](type(error), error, None)
                        raise SystemExit(1)
                    if action[1] == "interrupt":
                        callbacks["mouse"].__globals__["stop_from_terminal"](None, None)
                    if action[1] == "close":
                        window.visible = False
                        return 255
                    return ord('q')
                _, event, x, y = action
                callbacks["mouse"](event, x, y, 0, None)
                if event == cv2.EVENT_LBUTTONDOWN and calibration_holder:
                    measurements.append(len(calibration_holder[0].samples))
                return 255
            return 255 if action is None else ord(action)

        calibration_holder = []
        output = io.StringIO()
        errors = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            def make_calibration(path, width, height, setup=None):
                path = Path(directory) / "calibration.json"
                if local_map:
                    legacy = AimCalibration(path, width, height)
                    legacy.samples = [[100, 150, 1600, 1400], [500, 150, 1200, 1400],
                                      [100, 400, 1600, 1800], [500, 400, 1200, 1800],
                                      [300, 275, 1400, 1600]]
                    legacy.fit(method="piecewise_linear")
                calibration = AimCalibration(path, width, height, setup=setup)
                if initial_samples:
                    calibration.samples = [[x, y, *calibration.map(x, y)] for x, y in
                                           [(80, 60), (560, 60), (80, 400), (560, 400), (320, 240)]]
                    calibration.fit()
                calibration_holder.append(calibration)
                return calibration

            stack.enter_context(patch.dict("sys.modules", {
                "torch": fake_torch, "ultralytics": SimpleNamespace(YOLOWorld=lambda path: model),
            }))
            stack.enter_context(patch("aiming.AimCalibration", side_effect=make_calibration))
            stack.enter_context(patch("controls.ControlInput", side_effect=lambda:
                                     ControlInput(console=False)))
            stack.enter_context(patch("sys.argv", ["ML_Model.py", "--distance-mm", "1000"] +
                                      (["--calibrate"] if start_calibration else []) +
                                      (["--debug-detection"] if debug_detection else []) +
                                      (["--preview"] if preview else [])))
            stack.enter_context(patch("serial.tools.list_ports.comports", return_value=[
                SimpleNamespace(description="Arduino", device="TEST_PORT")]))
            serial_constructor = stack.enter_context(patch("serial.Serial", return_value=serial))
            stack.enter_context(patch("time.sleep"))
            stack.enter_context(patch("time.perf_counter", side_effect=lambda: clock.now))
            stack.enter_context(patch("cv2.VideoCapture", return_value=camera))
            for name in ("namedWindow", "resizeWindow", "setWindowProperty", "createTrackbar", "setTrackbarMin",
                         "imshow", "destroyAllWindows"):
                stack.enter_context(patch(f"cv2.{name}"))
            stack.enter_context(patch("cv2.getTrackbarPos", side_effect=lambda name, window:
                                     15 if name == "AI Conf %" else 1))
            stack.enter_context(patch("cv2.setMouseCallback", side_effect=lambda window, callback:
                                     callbacks.update(mouse=callback)))
            stack.enter_context(patch("cv2.waitKey", side_effect=wait_key))
            stack.enter_context(patch("cv2.getWindowProperty", side_effect=lambda *args:
                                     1 if window.visible else 0))
            original_put_text = cv2.putText

            def put_text(image, text, *args, **kwargs):
                rendered_text.append(text)
                return original_put_text(image, text, *args, **kwargs)

            stack.enter_context(patch("cv2.putText", side_effect=put_text))
            if csv_locked:
                csv_patcher = patch("nudge_calibration.NudgeCalibration.write_csv",
                                    side_effect=PermissionError("CSV open in spreadsheet"))
                csv_patcher.start()
                stack.callback(csv_patcher.stop)
            with redirect_stdout(output), redirect_stderr(errors):
                try:
                    result = runpy.run_path(str(Path(__file__).resolve().parents[1] / "ML_Model.py"))
                except SystemExit as exc:
                    self.assertIn(stop_kind, ("interrupt", "error"))
                    self.assertEqual(exc.code, 1 if stop_kind == "error" else 0)
                    result = callbacks["mouse"].__globals__
            if csv_locked:
                self.assertTrue(result["nudge_calibration"].csv_export_pending)
                self.assertIn("[CSV PENDING]", output.getvalue())
                csv_patcher.stop()
                with redirect_stdout(output):
                    self.assertTrue(result["nudge_calibration"].retry_csv_export(force=True))
            points = json.loads((Path(directory) / "calibration_points.json").read_text(encoding="utf-8"))["points"]
            rows = list(csv.DictReader(io.StringIO(
                (Path(directory) / "calibration_points.csv").read_text(encoding="utf-8"))))

        self.assertIn(initial_samples + (0 if preview else 1), measurements)
        self.assertEqual(len(points), 2)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(point["laser_above_camera_mm"] == 140 for point in points))
        self.assertTrue(all(point["target_distance_mm"] == 1000 for point in points))
        self.assertEqual((points[0]["pan_offset_us"], points[0]["tilt_offset_us"]), (2, -4))
        self.assertEqual((points[1]["pan_offset_us"], points[1]["tilt_offset_us"]), (-6, 2))
        self.assertEqual(points[0]["saved_reason"], "next_click")
        if stop_kind == "error":
            self.assertEqual(points[1]["saved_reason"], "error")
            self.assertEqual(points[1]["status"], "unconfirmed")
            self.assertFalse(points[1]["used_for_fit"])
            self.assertIn("simulated failure", errors.getvalue())
        else:
            self.assertEqual(points[1]["saved_reason"], "exit")
            self.assertTrue(all(point["used_for_fit"] == (not preview) for point in points))
        self.assertEqual(len(calibration_holder[0].samples), initial_samples +
                         (0 if preview else 1 if stop_kind == "error" else 2))
        if csv_locked:
            final_command = f"P{points[1]['pan_us']}T{points[1]['tilt_us']}S1\n".encode()
            self.assertIn(final_command, serial.commands)
        if local_map:
            self.assertTrue(auto_shots_seen)
            self.assertFalse(any(auto_shots_seen))
            self.assertTrue(any("CALIBRATION REQUIRED" in text for text in rendered_text))
        self.assertIn("[INPUT] d (terminal)", output.getvalue())
        if debug_detection:
            self.assertIn("[DETECTION]", output.getvalue())
            self.assertIn("best box=12%", output.getvalue())
            self.assertTrue(any(text.startswith("RAW box") for text in rendered_text))
        if not start_calibration:
            self.assertIn("[INPUT] k (camera window)", output.getvalue())
            if detector_case in ("box", "modest_box"):
                self.assertIn("CLICK-SELECTED", selected_modes)
                self.assertIn("AUTO-YOLO", selected_modes)
                self.assertIn((240, 52), selected_centers)
            elif detector_case == "flat_face":
                self.assertIn("FLAT-FACE", selected_modes)
                self.assertTrue(any(auto_shots_seen))
                self.assertIn("[BACKGROUND] Captured raw camera image", output.getvalue())
            else:
                self.assertEqual(selected_modes, [])
                self.assertFalse(any(auto_shots_seen))
                self.assertTrue(any("Shape preview only" in text for text in rendered_text))
        self.assertEqual(model_loaded[0], not start_calibration)
        if start_calibration:
            self.assertFalse(any(model_loaded))
        if preview:
            serial_constructor.assert_not_called()
            self.assertEqual(serial.commands, [])
        else:
            self.assertTrue(any(b"S1\n" in command for command in serial.commands))
            self.assertTrue(any(b"S2\n" in command for command in serial.commands))
        self.assertIsNone(result["nudge_calibration"].active)
        if not preview:
            self.assertFalse(serial.is_open)


if __name__ == "__main__":
    unittest.main()

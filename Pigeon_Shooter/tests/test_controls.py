import io
import subprocess
import sys
import unittest

from controls import ControlInput, button_at, normalize_key, parse_terminal_line


class ControlTests(unittest.TestCase):
    def test_uppercase_keys_and_escape(self):
        controls = ControlInput(console=False)
        self.assertEqual(controls.poll(ord('K')), ord('k'))
        self.assertEqual(controls.poll(ord('W')), ord('w'))
        self.assertEqual(controls.poll(27), ord('q'))
        self.assertIsNone(normalize_key(-1))
        self.assertIsNone(normalize_key(255))

    def test_lowercase_terminal_lines_work_without_any_opencv_key(self):
        controls = ControlInput(console=io.StringIO("w\na 3\nsave\nquit\n"))
        self.addCleanup(controls.close)
        controls.thread.join(timeout=2)
        self.assertFalse(controls.thread.is_alive())
        for key in "waaaeq":
            self.assertEqual(controls.poll(-1), ord(key))
            self.assertEqual(controls.source, "terminal")
        self.assertEqual(controls.poll(-1), -1)

    def test_complete_commands_are_validated_before_moving(self):
        self.assertEqual(parse_terminal_line("  W 5  "), list("wwwww"))
        self.assertEqual(parse_terminal_line("wwaassd"), list("wwaassd"))
        self.assertEqual(parse_terminal_line("fit"), ["v"])
        self.assertEqual(parse_terminal_line(""), [])
        for invalid in ("where", "w -5", "w 1000", "\xe0K"):
            with self.subTest(line=invalid), self.assertRaises(ValueError):
                parse_terminal_line(invalid)

    def test_program_can_exit_while_terminal_reader_is_waiting_for_a_line(self):
        code = ("from controls import ControlInput; import time; "
                "controls = ControlInput(); print('ready', flush=True); "
                "time.sleep(0.05); controls.close()")
        with subprocess.Popen([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            try:
                returncode = child.wait(timeout=5)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
            self.assertEqual(returncode, 0, child.stderr.read())

    def test_toolbar_calibration_and_nudge_without_keyboard(self):
        controls = ControlInput(console=False)
        controls.enqueue(button_at(20, 490, 640, 480))
        self.assertEqual(controls.poll(-1), ord('k'))
        self.assertEqual(controls.source, "button")
        controls.enqueue(button_at(20, 525, 640, 480))
        self.assertEqual(controls.poll(-1), ord('w'))
        self.assertIsNone(button_at(20, 479, 640, 480))
        self.assertIsNone(button_at(640, 490, 640, 480))


if __name__ == "__main__":
    unittest.main()

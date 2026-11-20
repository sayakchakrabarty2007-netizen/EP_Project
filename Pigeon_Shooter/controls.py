"""Merge camera keys/buttons and ordinary, echoed terminal command lines."""

from queue import SimpleQueue, Empty
import sys
import threading


COMMANDS = frozenset("kwasdbcfqvu0+-=_e")


def normalize_key(value):
    if isinstance(value, int):
        if value in (-1, 255) or not 0 <= value <= 127:
            return None
        value = chr(value)
    if not isinstance(value, str) or len(value) != 1:
        return None
    if value == "\x1b":
        return "q"
    value = value.lower()
    return value if value in COMMANDS else None


def parse_terminal_line(line):
    line = line.strip().lower()
    aliases = {"quit": "q", "exit": "q", "save": "e", "fit": "v"}
    line = aliases.get(line, line)
    if not line:
        return []
    if len(line) == 1 and normalize_key(line):
        return [line]
    if set(line) <= set("wasd"):
        if len(line) <= 100:
            return list(line)
    parts = line.split()
    if len(parts) == 2 and parts[0] in ("w", "a", "s", "d"):
        try:
            count = int(parts[1])
            if 1 <= count <= 100:
                return [parts[0]] * count
        except ValueError:
            pass
    raise ValueError("Type w/a/s/d, w 5, waassd, save, fit or quit, then Enter.")


class ControlInput:
    def __init__(self, console=None):
        self.console = sys.stdin if console is None else console
        self.pending = SimpleQueue()
        self.source = "none"
        self.stopped = threading.Event()
        self.thread = None
        if self.console:
            self.thread = threading.Thread(target=self._read_terminal, daemon=True,
                                           name="calibration-terminal")
            self.thread.start()

    def _read_terminal(self):
        # Use the normal console line editor/echo, not raw getwch() key stealing.
        try:
            while not self.stopped.is_set():
                line = self.console.readline()
                if not line:
                    break
                try:
                    commands = parse_terminal_line(line)
                except ValueError as exc:
                    print(f"[COMMAND] {exc}", flush=True)
                    continue
                if self.stopped.is_set():
                    break
                for key in commands:
                    self.enqueue(key, "terminal")
        except (OSError, ValueError) as exc:
            if not self.stopped.is_set():
                print(f"[TERMINAL] {exc}; camera keys/buttons are still available.", flush=True)

    def close(self):
        self.stopped.set()

    def enqueue(self, key, source="button"):
        key = normalize_key(key)
        if key is not None:
            self.pending.put((key, source))

    def poll(self, gui_key):
        # The caller must still call waitKey on every displayed frame to pump GUI events.
        self.enqueue(gui_key, "camera window")
        try:
            key, self.source = self.pending.get_nowait()
            return ord(key)
        except Empty:
            return -1


BUTTON_ROWS = (
    (("CAL K", "k"), ("SAVE E", "e"), ("FIT V", "v"),
     ("PULSE F", "f"), ("CLEAR C", "c"), ("QUIT Q", "q")),
    (("UP W", "w"), ("LEFT A", "a"), ("DOWN S", "s"), ("RIGHT D", "d"),
     ("SCALE +", "+"), ("SCALE -", "-"), ("SAMPLES U", "u"), ("RESET 0", "0")),
)
BUTTON_ROW_HEIGHT = 32


def control_buttons(width, image_height):
    """Use the same rectangles for drawing and hit testing, below camera pixels."""
    buttons = []
    for row, entries in enumerate(BUTTON_ROWS):
        for column, (label, key) in enumerate(entries):
            buttons.append((label, key,
                            (column * width // len(entries), image_height + row * BUTTON_ROW_HEIGHT,
                             (column + 1) * width // len(entries), image_height + (row + 1) * BUTTON_ROW_HEIGHT)))
    return buttons


def button_at(x, y, width, image_height):
    for _, key, (x1, y1, x2, y2) in control_buttons(width, image_height):
        if x1 <= x < x2 and y1 <= y < y2:
            return key
    return None

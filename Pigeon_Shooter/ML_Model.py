import argparse
import atexit
import cv2
import serial
import serial.tools.list_ports
import time
import sys
import signal
import warnings
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLOWorld
from aiming import AimCalibration, ShapeDetector
from box_detection import (BoxTargetSelector, Detection, MODEL_CLASSES,
                           DEFAULT_CONFIDENCE, MIN_CONFIDENCE, PROPOSAL_CONFIDENCE)
from controls import ControlInput, BUTTON_ROW_HEIGHT, BUTTON_ROWS, button_at, control_buttons
from nudge_calibration import NudgeCalibration
from mounting import CalibrationSetup
from flat_face_detection import FlatFaceDetector

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(description="Box tracking and measured laser calibration")
parser.add_argument("--calibrate", action="store_true",
                    help="Start in calibration mode without loading the detection model")
parser.add_argument("--distance-mm", type=float,
                    help="Measured camera-to-cardboard distance; keep that target plane fixed for all points")
parser.add_argument("--setup-config", type=Path, default=Path(__file__).resolve().parent / "mounting_config.json")
parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE,
                    help="Box acquisition threshold, 0.05 to 0.95 (default: 0.15)")
parser.add_argument("--model", type=Path, help="Optional local YOLO-World weights")
parser.add_argument("--debug-detection", action="store_true",
                    help="Show raw low-confidence model proposals and print rejection diagnostics")
parser.add_argument("--preview", action="store_true", help="Detection preview without opening Arduino or moving servos")
options = parser.parse_args()
if not MIN_CONFIDENCE <= options.confidence <= 0.95:
    parser.error("--confidence must be between 0.05 and 0.95")
try:
    setup = CalibrationSetup.load(options.setup_config)
    if options.distance_mm is not None:
        setup = setup.at_distance(options.distance_mm)
except (OSError, KeyError, TypeError, ValueError) as exc:
    parser.error(str(exc))

# ================= 1. PRECISION & TIMING TUNING =================
BAUD_RATE = 115200
FIRE_CYCLE_SEC = 1.00             # Fires a 400ms laser shot every 1.0 second
SMOOTH_ALPHA = 0.25               # Smooth servo coordinate filter
LEAD_TIME_SEC = 0.0               # Measure static error first; guessed lead creates extra deviation

# ================= 2. PROJECT-RELATIVE MODEL & CALIBRATION PATHS =================
PROJECT_DIR = Path(__file__).resolve().parent
CALIB_FILE = PROJECT_DIR / "turret_calibration.json"

# ================= 3. FREEZE-PROOF ARDUINO CONNECTION =================
def connect_arduino():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if any(k in p.description.upper() for k in ["ARDUINO", "CH340", "USB SERIAL", "USB-SERIAL", "SERIAL"]):
            try:
                s = serial.Serial(p.device, BAUD_RATE, timeout=0, write_timeout=0.05)
                time.sleep(2.0)
                s.reset_input_buffer()
                s.reset_output_buffer()
                print(f"[SUCCESS] Connected to Arduino on {p.device}!")
                return s
            except Exception as e:
                print(f"Port {p.device} busy: {e}")
    print("[WARNING] No Arduino connected. Running in visual simulation mode.")
    return None

ser = None if options.preview else connect_arduino()
if options.preview:
    print("[PREVIEW] Detection only; Arduino connection disabled.")

# ================= 4. GPU & YOLO-WORLD INITIALIZATION =================
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda:0":
    torch.backends.cudnn.benchmark = True
    print(f"[RTX 4060 ACTIVE] Accelerating on: {torch.cuda.get_device_name(0)}")

# Prefer the larger local v2 model on the GPU; retain the small model on CPU.
preferred = "yolov8l-worldv2.pt" if DEVICE.startswith("cuda") else "yolov8s-world.pt"
alternate = "yolov8s-world.pt" if DEVICE.startswith("cuda") else "yolov8l-worldv2.pt"
model_file = options.model or PROJECT_DIR / preferred
if options.model is None and not model_file.exists():
    model_file = PROJECT_DIR / alternate
model = None


def initialize_model():
    global model
    if model is None:
        if not model_file.is_file():
            parser.error(f"Local YOLO-World weights not found: {model_file}")
        print(f"[MODEL] Loading {model_file.name}; controls become available when the camera opens.", flush=True)
        model = YOLOWorld(str(model_file))
        model.to(DEVICE)
        model.set_classes(list(MODEL_CLASSES))
        model.predict(np.zeros((480, 640, 3), dtype=np.uint8), device=DEVICE, verbose=False)
        print("[MODEL] Ready.", flush=True)


if not options.calibrate:
    initialize_model()

# ================= 5. CAMERA SETUP =================
def connect_camera():
    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened() and cap.read()[0]:
            return cap
        cap.release()
        cap = cv2.VideoCapture(idx)
        if cap.isOpened() and cap.read()[0]:
            return cap
        cap.release()
    return None

cap = connect_camera()
if cap is None:
    print("[ERROR] Could not open camera.")
    sys.exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
calibration = AimCalibration(CALIB_FILE, frame_width, frame_height, setup=setup)
nudge_calibration = NudgeCalibration(calibration)
print(f"[CALIBRATION] {calibration.load_message}")
print(f"[MOUNT] {setup.describe()}")
if calibration.fitted_setup is not None:
    print(f"[CALIBRATED PLANE] {calibration.fitted_setup.target_distance_mm:g}mm; target depth is not measured by this camera.")
if options.calibrate and setup.target_distance_mm is None:
    print("[POINT LOGGING] Distance unspecified: offsets can be saved, but fitting needs a new fixed-plane session with --distance-mm.")
print(f"[CAMERA] {frame_width}x{frame_height} | calibration: {CALIB_FILE}")
print(f"[POINT LOG] {nudge_calibration.csv_path}")
print(f"[POINT LOG] {nudge_calibration.json_path}")

WINDOW_NAME = "Precision Calibrated Laser Turret"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 940, 700)
controls = ControlInput()
last_input = "none - terminal: lowercase command + Enter"

# Expose confidence and geometry independently so missed detections can be diagnosed.
def nothing(x):
    pass
cv2.createTrackbar("AI Conf %", WINDOW_NAME, round(options.confidence * 100), 95, nothing)
cv2.setTrackbarMin("AI Conf %", WINDOW_NAME, round(MIN_CONFIDENCE * 100))
cv2.createTrackbar("Shape preview", WINDOW_NAME, 0, 1, nothing)
cv2.createTrackbar("Flat faces", WINDOW_NAME, 1, 1, nothing)

# ================= 6. CALIBRATED MICROSECOND MAPPER & SENDER =================
last_send_time = 0
last_sent_pan, last_sent_tilt = 1500, 1500
position_ready_at = 0
serial_rx = ""
laser_on_until = 0
last_fire_pulses = None
last_fire_time = 0
serial_error = ""

def pixel_to_microseconds(px, py):
    return calibration.map(px, py)

def send_turret_command(pan_us, tilt_us, fire_shot=False, force_send=False):
    global last_send_time, last_sent_pan, last_sent_tilt, position_ready_at, serial_error
    t_now = time.perf_counter()
    pan_us, tilt_us = int(np.clip(pan_us, 600, 2400)), int(np.clip(tilt_us, 600, 2400))

    if not fire_shot and not force_send and (t_now - last_send_time) < 0.040:
        return
    if not fire_shot and not force_send and abs(pan_us - last_sent_pan) < 3 and abs(tilt_us - last_sent_tilt) < 3:
        return

    shot_flag = 1 if fire_shot else 0

    if ser and ser.is_open:
        try:
            command = f"P{pan_us}T{tilt_us}S{shot_flag}\n".encode()
            if ser.write(command) != len(command):
                raise serial.SerialTimeoutException("Incomplete serial write")
            serial_error = ""
        except (serial.SerialException, OSError) as exc:
            serial_error = f"SERIAL ERROR: {exc}"
            return
    if pan_us != last_sent_pan or tilt_us != last_sent_tilt:
        travel = max(abs(pan_us - last_sent_pan), abs(tilt_us - last_sent_tilt)) / 1250.0
        position_ready_at = t_now + travel + 0.30
    last_sent_pan, last_sent_tilt = pan_us, tilt_us
    last_send_time = t_now


def cancel_shot():
    """S2 cancels a queued/active shot without changing servo movement tuning."""
    if ser and ser.is_open:
        try:
            ser.write(f"P{last_sent_pan}T{last_sent_tilt}S2\n".encode())
        except (serial.SerialException, OSError) as exc:
            print(f"[SERIAL] Could not cancel shot: {exc}")


def read_arduino_status():
    global serial_rx, laser_on_until, last_fire_pulses, last_fire_time
    if not ser or not ser.is_open:
        return
    try:
        serial_rx += ser.read(ser.in_waiting).decode("ascii", errors="ignore")
        while "\n" in serial_rx:
            line, serial_rx = serial_rx.split("\n", 1)
            parts = line.strip().split()
            if len(parts) == 3 and parts[0] == "FIRE":
                last_fire_pulses = (int(parts[1]), int(parts[2]))
                last_fire_time = time.perf_counter()
                laser_on_until = last_fire_time + 0.4
        serial_rx = serial_rx[-256:]
    except (serial.SerialException, OSError, ValueError) as exc:
        print(f"[SERIAL] Status read failed: {exc}")

# ================= 7. CLICK SELECTION OF CONFIRMED AI BOXES =================
target_selector = BoxTargetSelector(frame_width, frame_height)
face_selector = BoxTargetSelector(frame_width, frame_height, confirm_frames=5, confirm_seconds=0.35)
face_detector = FlatFaceDetector()
visible_candidates = []
calibration_mode = options.calibrate
calibration_target = None
last_calibration_pulse_time = 0


def report_saved_point(point):
    if point is not None:
        print(f"[SAVED] Target ({point['target_x']}, {point['target_y']}) | "
              f"pan offset {point['pan_offset_us']:+d}us, tilt offset {point['tilt_offset_us']:+d}us | "
              f"final pulses {point['pan_us']}, {point['tilt_us']}us | {point['status']}", flush=True)


def finish_calibration_point(reason, accept=True):
    global calibration_target
    point = nudge_calibration.finish(reason, accept=bool(accept and ser and ser.is_open and not serial_error))
    calibration_target = None
    report_saved_point(point)
    return point

def on_mouse_click(event, x, y, flags, param):
    global calibration_target, smooth_x, smooth_y
    global last_calibration_pulse_time, status_banner_text, status_banner_timer
    if y >= frame_height:
        if event == cv2.EVENT_LBUTTONDOWN:
            controls.enqueue(button_at(x, y, frame_width, frame_height))
        return
    if calibration_mode:
        if event == cv2.EVENT_LBUTTONDOWN:
            report_saved_point(nudge_calibration.select(
                x, y, simulation=not bool(ser and ser.is_open),
                accept_previous=bool(ser and ser.is_open and not serial_error)))
            calibration_target = (x, y)
            cancel_shot()
            send_turret_command(*nudge_calibration.pulses, fire_shot=True, force_send=True)
            last_calibration_pulse_time = time.perf_counter()
            status_banner_text = f"Target ({x},{y}): align with w/a/s/d. Next LEFT click saves this point."
            status_banner_timer = last_calibration_pulse_time + 5
            print(f"[TARGET] ({x}, {y}) | use w/a/s/d; next left-click saves offsets.", flush=True)
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        if target_selector.select_at(x, y) or face_selector.select_at(x, y):
            smooth_x = smooth_y = None
            status_banner_text = "Selected confirmed target; detection stays active."
            print(f"[BOX SELECTED] Confirmed box at ({x}, {y}).", flush=True)
        else:
            status_banner_text = "No confirmed target under pointer. For plain faces: remove target and press B first."
            print("[BOX SELECT] No confirmed AI box at that position.", flush=True)
        status_banner_timer = time.perf_counter() + 3
    elif event == cv2.EVENT_RBUTTONDOWN:
        clear_tracking()
        print("[BOX SELECTION CLEARED] Auto-Detect Active.")

cv2.setMouseCallback(WINDOW_NAME, on_mouse_click)

# ================= 8. MAIN AUTO-DETECT + CALIBRATION LOOP =================
shape_detector = ShapeDetector()
ignored_bg_boxes = []      # Stores (cx, cy) of wall posters/lights when 'b' is pressed
smooth_x, smooth_y = None, None
prev_smooth_x, prev_smooth_y = None, None
prev_time = None

last_shot_trigger_time = 0
last_valid_box = None
last_seen_time = 0
status_banner_text = ("CALIBRATION: LEFT click target, W/A/S/D align, next LEFT click saves."
                      if calibration_mode else "K: measured calibration | AUTO detection works without clicking")
status_banner_timer = time.perf_counter() + 5.0
raw_ai_boxes = []
had_target = False
last_detection_debug = 0


def clear_tracking():
    global last_valid_box, smooth_x, smooth_y, prev_time
    global had_target
    last_valid_box = None
    smooth_x = smooth_y = prev_time = None
    had_target = False
    shape_detector.reset()
    target_selector.reset()
    face_selector.reset()
    cancel_shot()

print("\n================= LASER OFFSET & TRACKING CONTROLS =================")
print(" [TERMINAL]: Type lowercase w/a/s/d and press Enter. Example: w 5 + Enter.")
print("             Typed letters echo normally. save / fit / quit + Enter also work.")
print(" [CAMERA]: Click video and use W/A/S/D directly, or use buttons below it.")
print(f"          Terminal input: {'available' if controls.console else 'unavailable; use image/buttons'}")
print(f"          Starting mode: {'CALIBRATION' if calibration_mode else 'AUTO'}")
print(" [FIX LASER DISPLACEMENT IN REAL TIME]:")
print("   - 'w' / 's'   : Nudge Laser Beam UP / DOWN")
print("   - 'a' / 'd'   : Nudge Laser Beam LEFT / RIGHT")
print("   - '+' / '-'   : Increase / Decrease Servo Travel Scale (if off near edges)")
print("   - '0'         : Reset mapping, measurements and offsets")
print(" [MEASURE DEVIATION ON A FIXED TARGET PLANE]:")
print("   - Keep cardboard fixed: mounting height is 140mm; target depth must not vary.")
print("   - 'k'         : Toggle calibration mode (stops automatic tracking/shots)")
print("   - Left-Click  : Save previous point and select the next target")
print("   - W/A/S/D     : Move laser for this target only; laser pulses automatically")
print("   - 'e' / save  : Save current point; next click or quit also saves it")
print("   - 'v' / fit   : Fit mapping after 5+ aligned points (9 recommended)")
print("   - 'u'         : Clear measurement samples; '0' resets all calibration")
print(" [DETECTION CONTROLS]:")
print("   - 'b'         : Ignore current background objects (do without box in hand)")
print("   - 'c'         : Clear background ignore list")
print("   - Left-Click  : Select a confirmed AI box (Right-Click to release)")
print("   - B           : Capture background with target REMOVED; enables plain flat-face detection")
print("   - Flat faces  : Foreground rectangle + plain face + five-frame confirmation (not an AI class)")
print("   - 'f'         : Manual Test-Fire | 'q' : Quit")
print("====================================================================\n")

cleanup_done = False
previous_sigint = signal.getsignal(signal.SIGINT)
previous_excepthook = sys.excepthook


def cleanup(reason="exit", accept=True):
    global cleanup_done
    if cleanup_done:
        return
    cleanup_done = True
    try:
        finish_calibration_point(reason, accept=accept)
        nudge_calibration.retry_csv_export(force=True)
        if nudge_calibration.points:
            print(f"[CALIBRATION SAVED] {nudge_calibration.json_path}", flush=True)
            if nudge_calibration.csv_export_pending:
                print("[CSV PENDING] Close the spreadsheet, then run: python nudge_calibration.py --export-csv", flush=True)
            else:
                print(f"[CSV SAVED] {nudge_calibration.csv_path}", flush=True)
    except (OSError, ValueError) as exc:
        print(f"[SAVE ERROR] {exc}", flush=True)
    finally:
        cancel_shot()
        controls.close()
        cap.release()
        cv2.destroyAllWindows()
        if ser and ser.is_open:
            ser.close()
        signal.signal(signal.SIGINT, previous_sigint)
        sys.excepthook = previous_excepthook
        atexit.unregister(cleanup)


def stop_from_terminal(signum, frame):
    cleanup()
    raise SystemExit(0)


def handle_unhandled_exception(exc_type, exc, traceback):
    # A crash can occur between recording a requested nudge and sending it to hardware.
    # Retain that point as unconfirmed; never add it as an aligned fitting sample.
    cleanup(reason="error", accept=False)
    previous_excepthook(exc_type, exc, traceback)


atexit.register(cleanup)
signal.signal(signal.SIGINT, stop_from_terminal)
sys.excepthook = handle_unhandled_exception
window_shown = False

while cap.isOpened():
    if window_shown:
        try:
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break  # Some Windows OpenCV backends raise after the window is closed.
    t_now = time.perf_counter()
    nudge_calibration.retry_csv_export()
    success, frame = cap.read()
    if not success:
        print("[CAMERA ERROR] Frame capture failed; stopping instead of skipping input forever.", flush=True)
        break
    clean_frame = frame.copy()

    read_arduino_status()

    conf_thresh = max(round(MIN_CONFIDENCE * 100), cv2.getTrackbarPos("AI Conf %", WINDOW_NAME)) / 100.0
    raw_ai_boxes = []
    rejected_size = rejected_background = 0
    shape_count = 0
    chosen = None
    if not calibration_mode:
        initialize_model()
        # Retrieve weak proposals too: otherwise a high model cutoff hides whether
        # a real box is absent, below the acquisition threshold, or misclassified.
        results = model.predict(frame, device=DEVICE, conf=PROPOSAL_CONFIDENCE, iou=0.45,
                                agnostic_nms=False, imgsz=640, max_det=50, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append(Detection(tuple(map(int, box.xyxy[0])), float(box.conf[0]), int(box.cls[0])))
        selected_box = target_selector.update(detections, time.perf_counter(), conf_thresh, ignored_bg_boxes)
        face_target = None
        if cv2.getTrackbarPos("Flat faces", WINDOW_NAME):
            face_target = face_selector.update(face_detector.detect(clean_frame), time.perf_counter(), 0.50)
        else:
            face_selector.reset()
        # Prefer a semantic box. Geometric faces are explicitly identified and
        # only available after the operator captured an empty reference scene.
        if selected_box is None and face_target is not None:
            selected_box = face_target
        if options.debug_detection:
            for detection in sorted(detections, key=lambda item: item.confidence, reverse=True)[:8]:
                x1, y1, x2, y2 = detection.bbox
                name = MODEL_CLASSES[detection.class_id] if 0 <= detection.class_id < len(MODEL_CLASSES) else "other"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (140, 140, 140), 1)
                cv2.putText(frame, f"RAW {name} {detection.confidence:.0%}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
            if t_now - last_detection_debug >= 2.0:
                print(f"[DETECTION] {target_selector.status()} | {target_selector.diagnostics()} | "
                      f"raw={target_selector.counts['raw']} non-box={target_selector.counts['non_box']} "
                      f"eligible={len(target_selector.proposals)} size={target_selector.counts['geometry']} "
                      f"BG={target_selector.counts['ignored']}", flush=True)
                last_detection_debug = t_now
        raw_ai_boxes = [detection.bbox for detection in target_selector.proposals]
        rejected_size = target_selector.counts["geometry"]
        rejected_background = target_selector.counts["ignored"]
        visible_candidates = [track.detection.candidate() for track in target_selector.confirmed]
        if selected_box is not None:
            chosen = selected_box.candidate(face_selector.selected_manually if selected_box.source == "FLAT-FACE"
                                            else target_selector.selected_manually)
        # Other confirmed boxes can be clicked, but only the sticky selected target is aimed at.
        for track in target_selector.confirmed:
            if track.identifier != target_selector.active_id:
                x1, y1, x2, y2 = track.detection.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 170, 70), 1)
        last_valid_box = chosen
        if chosen is not None:
            last_seen_time = t_now
    else:
        visible_candidates = []

    # Edges are a visual diagnostic only. They never create a target or a laser request.
    if not calibration_mode and cv2.getTrackbarPos("Shape preview", WINDOW_NAME):
        for x1, y1, x2, y2 in shape_detector.detect(frame):
            shape_count += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 120), 1)
    else:
        shape_detector.reset()
    fresh_detection = chosen is not None

    # --- SMOOTH SERVO GLIDE & CONTINUOUS INTERVAL FIRING ---
    if chosen is not None:
        _, cx, cy, x1, y1, x2, y2, conf, mode_label = chosen

        if smooth_x is None:
            smooth_x, smooth_y = float(cx), float(cy)
            prev_smooth_x, prev_smooth_y = smooth_x, smooth_y
            prev_time = t_now
        else:
            smooth_x = (SMOOTH_ALPHA * cx) + ((1.0 - SMOOTH_ALPHA) * smooth_x)
            smooth_y = (SMOOTH_ALPHA * cy) + ((1.0 - SMOOTH_ALPHA) * smooth_y)

        dt = max(t_now - prev_time, 0.01)
        vx = (smooth_x - prev_smooth_x) / dt
        vy = (smooth_y - prev_smooth_y) / dt
        speed = np.hypot(vx, vy)

        prev_smooth_x, prev_smooth_y = smooth_x, smooth_y
        prev_time = t_now

        if speed > 50.0:
            aim_x = int(np.clip(smooth_x + vx * LEAD_TIME_SEC, 15, frame_width - 15))
            aim_y = int(np.clip(smooth_y + vy * LEAD_TIME_SEC, 15, frame_height - 15))
        else:
            aim_x, aim_y = int(smooth_x), int(smooth_y)

        pan_us, tilt_us = pixel_to_microseconds(aim_x, aim_y)
        inside_calibrated_area = calibration.covers(aim_x, aim_y)

        # Only fresh confirmed semantic boxes or background-qualified flat faces reach this path.
        if not inside_calibrated_area:
            cancel_shot()
        elif fresh_detection and (t_now - last_shot_trigger_time) >= FIRE_CYCLE_SEC:
            send_turret_command(pan_us, tilt_us, fire_shot=True)
            last_shot_trigger_time = t_now
        else:
            send_turret_command(pan_us, tilt_us, fire_shot=False)

        # Draw Box & Target HUD
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 190, 0), 2)
        cv2.circle(frame, (int(smooth_x), int(smooth_y)), 5, (0, 255, 255), -1)

        if not inside_calibrated_area:
            cv2.drawMarker(frame, (aim_x, aim_y), (0, 0, 255), cv2.MARKER_CROSS, 26, 2)
            message = ("CALIBRATION REQUIRED FOR THIS MOUNT / PLANE" if calibration.matrix is None
                       else "OUTSIDE CALIBRATED AREA - shots paused")
            cv2.putText(frame, message,
                        (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)
        elif t_now < laser_on_until:
            cv2.circle(frame, (aim_x, aim_y), 20, (0, 0, 255), 2)
            cv2.drawMarker(frame, (aim_x, aim_y), (255, 255, 255), cv2.MARKER_CROSS, 28, 2)
            cv2.putText(frame, f"LASER ON (Arduino) | requested {pan_us}us, {tilt_us}us",
                        (x1, max(22, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 255), 2)
        else:
            cv2.circle(frame, (aim_x, aim_y), 14, (0, 255, 0), 2)
            cv2.drawMarker(frame, (aim_x, aim_y), (0, 255, 0), cv2.MARKER_CROSS, 26, 2)
            label = (f"{mode_label} (geometry, not AI)" if mode_label.startswith("FLAT-FACE")
                     else f"{mode_label} {int(conf*100)}%")
            cv2.putText(frame, f"{label} ({cx},{cy}) -> {pan_us}us, {tilt_us}us",
                        (x1, max(22, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    else:
        smooth_x, smooth_y = None, None

    if had_target and not fresh_detection:
        cancel_shot()
    had_target = fresh_detection

    if calibration_mode:
        if calibration_target is not None:
            pan_us, tilt_us = nudge_calibration.pulses
            pulse_due = t_now >= position_ready_at and t_now - last_calibration_pulse_time >= 0.75
            send_turret_command(pan_us, tilt_us, fire_shot=pulse_due)
            if pulse_due:
                last_calibration_pulse_time = t_now
            cv2.drawMarker(frame, calibration_target, (0, 255, 255), cv2.MARKER_CROSS, 25, 2)
            point = nudge_calibration.active
            cv2.putText(frame, f"THIS POINT: pan {point['pan_offset_us']:+d}us tilt {point['tilt_offset_us']:+d}us | {pan_us}, {tilt_us}us",
                        (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
        cv2.putText(frame, f"LEFT click target | W/A/S/D align | next LEFT click saves | samples={len(calibration.samples)}",
                    (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0, 255, 255), 2)
    else:
        counts = target_selector.counts
        diagnostics = (f"AI raw={counts.get('raw',0)} non-box={counts.get('non_box',0)} "
                       f"eligible={len(raw_ai_boxes)} confirmed={len(target_selector.confirmed)} "
                       f"size={rejected_size} BG={rejected_background}")
        cv2.putText(frame, diagnostics, (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 255, 255), 1)
        cv2.putText(frame, target_selector.status(), (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if cv2.getTrackbarPos("Flat faces", WINDOW_NAME):
            face_status = "FLAT FACE CONFIRMED" if face_selector.target is not None else face_detector.message
            cv2.putText(frame, face_status, (10, 213), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 210, 100), 1)
        cv2.putText(frame, target_selector.diagnostics(), (10, frame_height - 102),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 220, 220), 1)
        if shape_count:
            cv2.putText(frame, f"Shape preview only: {shape_count} outlines (not targets)",
                        (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    # Bottom HUD: Shows current live Laser Calibration Offsets!
    if calibration.method == "piecewise_linear":
        polygon = cv2.convexHull(calibration.control_points[:, :2].astype(np.float32)).astype(np.int32)
        cv2.polylines(frame, [polygon], True, (180, 100, 255), 1)
    cv2.putText(frame, f"OFFSET: Pan={calibration.pan_offset_us:+d}us Tilt={calibration.tilt_offset_us:+d}us Scale={calibration.span_scale:.2f} | {'FITTED' if calibration.matrix is not None else 'ESTIMATED'}",
                (10, frame_height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

    if (t_now - status_banner_timer) < 0.0:
        cv2.putText(frame, status_banner_text, (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)

    fps = 1.0 / max(time.perf_counter() - t_now, 1e-5)
    cv2.putText(frame, f"FPS: {int(fps)} | W/A/S/D: Align Laser | B:Ignore BG | Click:Select AI box",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 120), 2)

    if not ser or not ser.is_open or serial_error:
        cv2.putText(frame, serial_error or "SIMULATION: Arduino disconnected", (10, frame_height - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(frame, f"MODE: {'CALIBRATION' if calibration_mode else 'AUTO'} | INPUT: {last_input}",
                (10, frame_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    if nudge_calibration.csv_export_pending and nudge_calibration.csv_export_error:
        cv2.putText(frame, "CSV busy - JSON saved. Close spreadsheet to refresh CSV.",
                    (10, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 190, 255), 1)
    displayed_distance = setup.target_distance_mm
    if displayed_distance is None and not calibration_mode and calibration.fitted_setup is not None:
        displayed_distance = calibration.fitted_setup.target_distance_mm
    plane_label = f"plane {displayed_distance:g}mm" if displayed_distance is not None else "recording distance not set"
    cv2.putText(frame, f"MOUNT: {setup.laser_above_camera_mm:g}mm above lens | {plane_label}",
                (10, frame_height - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 220, 220), 1)
    toolbar = np.full((BUTTON_ROW_HEIGHT * len(BUTTON_ROWS), frame_width, 3), 35, dtype=np.uint8)
    display = np.vstack((frame, toolbar))
    for label, command, (x1, y1, x2, y2) in control_buttons(frame_width, frame_height):
        color = (0, 210, 255) if command == 'k' and calibration_mode else (170, 170, 170)
        cv2.rectangle(display, (x1, y1), (x2 - 1, y2 - 1), color, 1)
        cv2.putText(display, label, (x1 + 5, y1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
    cv2.imshow(WINDOW_NAME, display)
    window_shown = True

    # ================= 9. LIVE KEYBOARD CALIBRATION & CONTROLS =================
    key = controls.poll(cv2.waitKey(1))
    if key != -1:
        last_input = f"{chr(key)} ({controls.source})"
        print(f"[INPUT] {last_input}", flush=True)
    if key == ord('q'):
        break
    elif key == ord('k'):
        finish_calibration_point("mode_change")
        calibration_mode = not calibration_mode
        clear_tracking()
        status_banner_text = "LEFT click target, W/A/S/D align, next LEFT click saves." if calibration_mode else "AUTO detection active."
        print(f"[MODE] {'CALIBRATION' if calibration_mode else 'AUTO'}", flush=True)
        status_banner_timer = t_now + 6
    elif key in (ord('w'), ord('s'), ord('a'), ord('d')):
        if calibration_mode:
            if nudge_calibration.active is None:
                status_banner_text = "Left-click a target first."
            else:
                pan, tilt = nudge_calibration.nudge(chr(key))
                cancel_shot()
                send_turret_command(pan, tilt, fire_shot=True, force_send=True)
                last_calibration_pulse_time = time.perf_counter()
                point = nudge_calibration.active
                status_banner_text = f"Point offset: pan {point['pan_offset_us']:+d}us tilt {point['tilt_offset_us']:+d}us (autosaved)"
                print(f"[ADJUST] {status_banner_text}", flush=True)
        else:
            if key == ord('w'):
                calibration.tilt_offset_us -= 6
            elif key == ord('s'):
                calibration.tilt_offset_us += 6
            elif key == ord('a'):
                calibration.pan_offset_us += 6
            else:
                calibration.pan_offset_us -= 6
            calibration.save()
            status_banner_text = "Global tracking offset updated."
        status_banner_timer = t_now + 2
    elif key in [ord('+'), ord('=')]:
        calibration.span_scale = min(1.8, calibration.span_scale + 0.05)
        calibration.save()
        cancel_shot()
        status_banner_text = f"INCREASED TRAVEL SCALE: {calibration.span_scale:.2f}"
        status_banner_timer = t_now + 1.5
    elif key in [ord('-'), ord('_')]:
        calibration.span_scale = max(0.4, calibration.span_scale - 0.05)
        calibration.save()
        cancel_shot()
        status_banner_text = f"DECREASED TRAVEL SCALE: {calibration.span_scale:.2f}"
        status_banner_timer = t_now + 1.5
    elif key == ord('0'):
        finish_calibration_point("reset", accept=False)
        calibration.reset()
        cancel_shot()
        status_banner_text = "RESET LASER CALIBRATION TO DEFAULT!"
        status_banner_timer = t_now + 1.5
    elif key == ord('u'):
        finish_calibration_point("clear_fit_samples")
        calibration.samples.clear()
        calibration.save()
        status_banner_text = "Fit samples cleared; CSV/JSON point history retained."
        status_banner_timer = t_now + 2
    elif key == ord('v') and calibration_mode:
        try:
            finish_calibration_point("fit")
            report = nudge_calibration.fit_latest()
            rms = report['affine_equivalent_rms_px']
            status_banner_text = f"Applied {report['selected_point_count']} latest-session points: {report['method']}. Check NEW targets."
            print(f"[CALIBRATION] {status_banner_text}")
            print(f"[CALIBRATION] Affine model disagreement: {rms:.1f}px RMS; detailed results in calibration_fit_report.json")
            cancel_shot()
        except ValueError as exc:
            status_banner_text = str(exc)
            print(f"[CALIBRATION] {exc}", flush=True)
        status_banner_timer = t_now + 8
    elif key == ord('e') and calibration_mode:
        finish_calibration_point("save_command")
        cancel_shot()
        status_banner_text = "Point saved. Left-click the next target."
        status_banner_timer = t_now + 3
    # --- BACKGROUND & FIRE CONTROLS ---
    elif key == ord('b'):
        ignored_bg_boxes = [((x1 + x2) // 2, (y1 + y2) // 2) for x1, y1, x2, y2 in raw_ai_boxes]
        ignored_bg_boxes.extend((c[1], c[2]) for c in visible_candidates)
        clear_tracking()
        face_detector.capture(clean_frame)
        status_banner_text = "BACKGROUND CAPTURED. Introduce the box; keep camera fixed."
        print("[BACKGROUND] Captured raw camera image. Introduce a plain rectangular face; hold it steady.", flush=True)
        status_banner_timer = t_now + 2.0
    elif key == ord('c'):
        ignored_bg_boxes.clear()
        clear_tracking()
        face_detector.clear()
        status_banner_text = "CLEARED ALL FILTERS!"
        status_banner_timer = t_now + 1.5
    elif key == ord('f'):
        if calibration_mode and calibration_target is None:
            status_banner_text = "Left-click a requested point first."
        elif not calibration_mode and chosen is not None and not inside_calibrated_area:
            status_banner_text = "Target is outside the measured calibration area; add calibration points there first."
        elif calibration_mode and time.perf_counter() < position_ready_at:
            status_banner_text = "Wait for movement/settling, then press F."
        else:
            send_turret_command(last_sent_pan, last_sent_tilt, fire_shot=True, force_send=True)
            status_banner_text = f"LASER REQUESTED at {last_sent_pan}us, {last_sent_tilt}us."
        status_banner_timer = t_now + 1.5

cleanup()

# Box detection and laser alignment

## Run

Upload `main.cpp` to the Arduino (with the Servo library). Pins remain **pan 10, tilt 9, laser signal 12**, baud **115200**. The existing 5 us / 4 ms servo glide is preserved.

Run `python ML_Model.py` with OpenCV, NumPy, PyTorch, Ultralytics and pyserial installed. Model weights and `turret_calibration.json` are located relative to the script, so launching from another working directory uses the same calibration. The program explicitly displays simulation mode if the Arduino is disconnected.

### Current mounting: laser 140 mm above the webcam

`mounting_config.json` defines the laser beam center **140 mm above the camera lens center**, with **0 mm horizontal separation**. Keep the camera fixed to the servo base. Mounting dimensions are stored as calibration metadata; they are not added to the fitted servo pulses a second time.

The configured working plane is now **approximately 1200 mm from the camera lens**. Start a new fixed-plane calibration with that measured camera-to-cardboard distance:

```powershell
python ML_Model.py --calibrate --distance-mm 1200
```

`1200` corresponds to the current board position of approximately 1.2 metres. Replace it if the measured working distance changes. Fix a flat board or use a stationary wall; click different points on that same plane. Do not move a handheld cardboard box to different depths while collecting a session.

The startup log and video show the mounting height and declared distance. If `--distance-mm` is omitted, the distance from `mounting_config.json` is used (currently 1200 mm). If both are unspecified, click-and-nudge logging still works, but the points have unknown target distance and **cannot be fitted as a fixed-plane calibration**. Height alone cannot determine the target's depth, camera intrinsics or servo pulse-to-angle conversion.

Old mappings without matching mounting/plane metadata, including the earlier floating-cardboard triangle map, are ignored. A previous active calibration file is archived as `turret_calibration.before_mount_change.json` (with numbered suffixes if needed) before new recording replaces it. AUTO aimed shots require a compatible fitted mapping. A valid saved fit is used at its recorded working plane; the webcam does not measure whether a real box is actually at that depth. Supplying a different `--distance-mm` prevents that map from being reused.

If you reposition the mounting again, change its `mount_id` in `mounting_config.json` and recalibrate. Merely entering the same height cannot detect a change in the camera/servo alignment.

### Terminal and camera controls

Restart the Python program after updating its code. There are now three ways to control it:

- **Camera window:** click the video to give it focus, then press a command key. Uppercase and lowercase both work. If a slider has keyboard focus, click the video again.
- **Terminal:** click the terminal running Python, **type lowercase commands and press Enter**. Normal terminal echo and line editing are used. Examples: `w`, `a`, `s`, `d`, `w 5` (five upward steps), or `wwaassd`. `save`, `fit` and `quit` also work. Use PowerShell, Command Prompt, or an IDE terminal that accepts stdin; an output-only pane cannot accept commands.
- **Mouse buttons:** the direction, save, fit and quit buttons below the video provide the same commands without typing.

Every accepted command prints `[INPUT] w (camera window/terminal/button)` in the terminal. The video shows the current mode, last input, and this target's correction.

To open calibration directly, without loading YOLO first:

```powershell
python ML_Model.py --calibrate --distance-mm 1200
```

Wait until the live camera window appears. It will show **MODE: CALIBRATION** immediately. YOLO is only initialized if you switch back to AUTO. Normal AUTO startup initializes YOLO before opening the camera; its startup messages show this stage. Input is processed between camera/inference frames, so slow inference can delay AUTO controls. Direct calibration avoids that inference path.

## Box detection and reducing random targets

Run normal tracking using the saved aiming calibration:

```powershell
python ML_Model.py --confidence 0.15
```

AUTO supports semantic box recognition and a separate **background-qualified flat-face detector**. An arbitrary clicked patch is never sufficient:

1. YOLO-World uses simple `box`, `cardboard box`, `plastic box` and `carton` prompts, alongside competing non-box classes such as hands, people, screens, books, walls and furniture. Only box-class results are eligible. On CUDA, the larger local `yolov8l-worldv2.pt` is preferred; CPU defaults to the smaller local model. `--model PATH` selects other local YOLO-World weights.
2. The model returns **proposals from 5% confidence** so diagnostics can reveal weak predictions. Target acquisition starts at **15%**, rather than the overly restrictive 35% cutoff. The slider supports 5–95% and controls acquisition, not the diagnostic proposal floor. Small visible boxes (at least 16 px per side and 350 px area) are allowed; tiny blobs, wall-sized boxes and extreme aspect ratios are still rejected.
3. A candidate needs at least **four matched detections in the latest six frames, over at least 0.20 seconds**. This tolerates brief recognition gaps. Alternating full-box/front-face predictions can associate when their centers and overlap agree. Duplicate detections from synonymous prompts count only once per frame. Single-frame flashes and unrelated detections at changing positions cannot immediately become targets.
4. A confirmed box stays selected even if another box gets a higher confidence in the next frame. If recognition disappears, automatic aim updates and shots stop on that frame. A short identity grace avoids instantly jumping to another box; recent evidence can support re-acquisition after a brief dropout, but a longer missing run needs new confirmation.
5. Left-clicking selects a confirmed target. Semantic recognition or foreground-face detection continues checking it every frame. Clicking an unrecognized patch does not start a template tracker or bypass confirmation. Right-click releases the selection and restarts acquisition.

The `Shape preview` slider is **off by default**. If enabled, it draws grey edge/rectangle outlines for inspection only: these shapes never create targets or laser requests. This is distinct from the foreground-qualified `Flat faces` detector below.

### Plain flat face not recognized by YOLO (background-assisted mode)

The supplied scene showed `best box=5%` with a strong person classification. Lowering confidence alone does not teach YOLO to recognize that plain face. Use the new background-assisted path:

```powershell
python ML_Model.py --preview --debug-detection
```

1. Keep the camera fixed. Remove the target from view; let lighting/exposure settle.
2. Press **B** in the video, or type `b` + Enter in the terminal. This captures the clean camera frame before UI overlays. The background capture lasts for this run only.
3. Introduce the target. Keep the entire rectangular face visible, with fingers away from its edges. Hold it steady for at least five camera frames.
4. Look for **FLAT FACE CONFIRMED** and **FLAT-FACE (geometry, not AI)**. `best box` may still be 5% because this detector is independent of YOLO's class score.

`--preview` never opens the serial port and sends no motor/laser commands. After verifying detection, use `python ML_Model.py`, recapture the background with **B**, and place the box on the calibrated plane around 1200 mm away for aiming. Do not hold an active laser target in front of your face.

`Flat faces` is enabled by default but does nothing until **B** captures a reference. It requires a closed convex quadrilateral with plausible side lengths/angles, predominantly changed pixels relative to the background, a mostly plain face, and five detections over at least 0.35 s. Multi-channel edges avoid dependence on a particular color. Existing static room rectangles, round blobs and arbitrary motion alone are insufficient. A large scene change pauses this path and requests recapture. **C** clears both ignore spots and the captured reference; **B** replaces it. With a box already present during capture, that box becomes background—remove it and recapture if needed.

This is geometric face recognition, not proof of a 3D cardboard box: a newly introduced plain book/card can also qualify. Strong texture, obscured edges, low contrast, glare or changing camera pose can prevent detection. Keep the camera fixed and recapture after changing the scene. Semantic YOLO recognition still runs alongside it, and is preferred when a confirmed box is available.

The HUD reports raw predictions, rejected non-box classes, eligible boxes, confirmed boxes and background ignores. It also shows the **best box score, acquisition threshold, and top predicted class**. `Checking box` means acquisition is still pending; `BOX CONFIRMED` identifies an acquired target; `TARGET LOST` means no fresh target is being aimed at.

### If boxes are missed

Run:

```powershell
python ML_Model.py --confidence 0.15 --debug-detection
```

Grey `RAW` rectangles display low-confidence model proposals and their actual class labels; they are not automatically confirmed targets. Debug mode also prints a diagnostic line about every two seconds. `best box=12% threshold=15%` means the acquisition cutoff is excluding that box; the slider can be lowered. `top=book ...` with no box proposal means semantic misclassification rather than a timing problem. `raw=0` means the model returned no prediction above the 5% proposal floor. `size` and `BG` identify geometry/background rejections. A screenshot showing the object plus these scores is useful for scene-specific diagnosis. Changing the confidence slider restarts confirmation under the new threshold.

Use **B with the real target removed** to capture the background and ignore current unwanted YOLO box proposals. **C** clears those ignores and the reference. A YOLO ignore spot excludes semantic detections within 55 pixels until cleared; the flat-face path instead compares actual image pixels against the captured scene. Increasing acquisition confidence affects YOLO, not the independent flat-face geometry checks.

No particular target color is required. The semantic path is still a pretrained open-vocabulary model, not a detector trained on your room and boxes. A persistently misclassified object can survive temporal confirmation. Consistently distinguishing all box types from similar objects may require labeled images of the actual boxes and background. Calibration controls continue to use arbitrary target clicks on the fixed board.

## Click-and-nudge calibration

Keep the **camera fixed relative to the pan/tilt base**. This mapping assumes servo angles correspond to positions in an unmoving camera image. If the camera itself rides on the pan/tilt head, this absolute pixel-to-pulse mapping needs to be replaced by relative visual-servo control.

Start with a stationary flat cardboard surface at the distance where you will normally aim. Keep the camera resolution, mounting, zoom and distance unchanged while measuring. Use the visible laser spot, rather than the software crosshair, as ground truth.

1. Run `python ML_Model.py --calibrate --distance-mm 1200`, replacing `1200` if the fixed board distance changes. K toggles calibration inside the app but retains the distance declared at startup.
2. **Left-click the target point.** A yellow cross marks it. The script aims there and automatically pulses the laser so you can see where it lands.
3. **Use W/A/S/D until the actual laser spot aligns with the yellow cross.** W/S move up/down; A/D move left/right. Each step is 2 microseconds of servo pulse correction. In the terminal, type e.g. `w 5` and press Enter for five steps; in the camera window, keys work directly. Pulsing continues automatically after movement, so F is optional.
4. **Left-click the next target.** This saves the previous target's final pulses and offsets, then selects the new point. Every new point starts from the current mapping with **zero local correction**; the previous point's nudge is not carried over.
5. Repeat at as many positions as needed. A 3 × 3 grid across the working area is useful.
6. **Type `quit` and press Enter**, press Q in the video, close the camera window, or press Ctrl+C. The last point is saved too. `save` + Enter (or E in the video) saves a point without selecting the next one.

The next click or normal exit treats your current adjustment as manually aligned. The script does not automatically detect the spot or independently verify that alignment. Right-clicking the actual spot is no longer part of calibration.

### Files available after stopping

Both files are kept beside `ML_Model.py` and retain points from previous runs:

- **`calibration_points.csv`** — open in Excel or a text editor.
- **`calibration_points.json`** — the same point history as structured data.

Each new point includes target X/Y pixels, starting pan/tilt pulses, adjusted pan/tilt pulses, **pan/tilt offsets in microseconds**, nudge count, timestamps, session ID, completion status, **mount ID, 140 mm vertical separation, horizontal separation, target distance and fixed-plane declaration**. The calculation is:

```text
pan_offset_us  = adjusted_pan_us  - starting_pan_us
tilt_offset_us = adjusted_tilt_us - starting_tilt_us
```

The files are updated **on selection and after every nudge**, not just on exit. Even if the process is forcibly stopped, the last persisted point remains with status `adjusting`. Completed points are marked `saved`. Serial-error points are retained as `unconfirmed`; simulated points are recorded but not used to fit a real mapping. Pulse corrections are not measured pixel or millimeter errors.

### CSV open in Excel / `WinError 5` while saving

Windows spreadsheet programs can prevent replacement of an open CSV. The **JSON point log is the primary saved record**; CSV is an export of that history. A CSV write/replace error now prints `[CSV PENDING]`, leaves camera/servo controls running, and retries about once per second while the application is processing frames. Close the CSV in Excel (or the program locking it); `[CSV UPDATED]` confirms it has caught up. The video also displays the pending-export status. Closing calibration still saves the JSON even if CSV export remains blocked.

After stopping, regenerate the CSV from the saved JSON without starting the camera or moving the servos:

```powershell
python nudge_calibration.py --export-csv
```

If the original CSV must stay open, export to a different filename:

```powershell
python nudge_calibration.py --export-csv --output calibration_points_copy.csv
```

An unexpected application error now saves an active point as `unconfirmed` instead of treating it as manually aligned. A crash may occur between recording a requested nudge and sending that command to the Arduino, so recheck that last point before using it for calibration. Failure to save the primary JSON is still reported as a save error; a blocked CSV export is not treated as a loss of the JSON record.

### Use the points to correct automatic aiming

Aligned points are also saved in `turret_calibration.json`. After collecting at least five well-spread positions (nine recommended), type **`fit` + Enter** or press **V**. This includes the current point, fits and saves the mapping from the **latest real session**, and resets local selection. Every selected point must declare the same mounting and fixed target-plane distance. Older sessions are not mixed in, accidental unadjusted `next_click` records are excluded, and a later alignment at the same coordinate supersedes its earlier attempt. Each program run creates a session, so collect at least five usable positions in the session you want to apply.

The application uses **strict affine fitting**, correcting offset, separate horizontal/vertical gains and cross-axis skew. Fits with over 15 equivalent pixels RMS disagreement are rejected. There is **no automatic triangle/interpolation fallback**. Inconsistent measurements should be checked for changing target depth, alignment errors or mechanical repeatability rather than forced into an exact-fitting map. This fitting statistic is not independent physical aiming accuracy.

Reset attempts are not accepted as aligned points. Where four boundary points and an interior point are available, `calibration_fit_report.json` also predicts the interior point from boundary points alone. This held-out prediction is reported separately from the all-point training fit; the actual laser must still be checked at new positions on the same board.

To apply the CSV after stopping, without opening the camera or Arduino:

```powershell
python calibration_fit.py
```

The offline command selects the latest real session, validates its mounting and fixed-plane metadata, saves `turret_calibration.json`, preserves the original mapping in `turret_calibration.before_csv_fit.json` if that backup does not already exist, and writes `calibration_fit_report.json`. It does not edit the raw CSV/JSON point history. `--session SESSION_ID` selects a particular session; `--method affine` is the default. An optional `--distance-mm` checks that the records match an expected target distance.

Historical floating-cardboard sessions have no known, constant target plane and cannot be reused or relabeled as 140 mm fixed-plane measurements. Their CSV/JSON records remain available for inspection, but a new fixed-board session is required for the current mounting.

After fitting, check new target positions between your original calibration points. Press **K** to return to automatic detection. **U** clears fitting samples while retaining the mapping and CSV/JSON history; **0** resets the mapping and fitting samples, also retaining the history. In AUTO mode, W/A/S/D still adjust the global tracking offset in 6 us steps.

The fitted map applies to **one target plane/distance**. It cannot recover depth from a single camera. If the error changes with box distance, that is consistent with camera/laser parallax: calibrate at the working distance or add distance-aware geometry. If the error changes depending on which direction the servos approached from, check horn mounting, backlash, flex and servo power. Software offsets cannot fully remove non-repeatable mechanical error. To convert a measured image error to approximate millimeters on a plane, use a known length on that same plane: `error_mm = error_px × known_length_mm / known_length_px`.

Guessed motion prediction is disabled initially to separate static calibration error from tracking lag. Once static checks pass, test moving boxes separately: camera/inference latency, smoothing, servo travel and the 120 ms settling pause all contribute to moving-target error. The firmware now restarts settling if the coordinate changes, and stops an active pulse when the target coordinate changes. Rapidly moving targets may therefore receive shorter/fewer pulses until stable. These servos have no position feedback; Arduino `FIRE` reports the output pulse coordinates, not measured shaft angles or proof of a hit.

## Verification

From this folder:

```powershell
python -B -m unittest discover -s tests -v
```

The regression tests cover stationary shape proposals, known camera/servo mappings, lowercase terminal lines, per-target corrections, and saving on next click, quit, window close and Ctrl+C using simulated hardware. Physical accuracy and real-scene detection must be checked on your setup using the procedure above.

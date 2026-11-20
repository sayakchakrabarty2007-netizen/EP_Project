import json, numpy as np

data = json.load(open('turret_calibration.json'))
samples = np.array(data['samples'])
method = data.get('method', 'affine')
rms = data['fit_info']['affine_rms_px']
residuals = data['fit_info']['affine_equivalent_residual_px']

print(f"Points collected  : {len(samples)}")
print(f"Fit method        : {method}")
print(f"Affine disagreement (non-linearity measure): {rms:.2f} px")
print(f"Pan offset        : {data['pan_offset_us']} us")
print(f"Tilt offset       : {data['tilt_offset_us']} us")

if method == "piecewise_linear":
    print()
    print("PIECEWISE-LINEAR active: each control point has 0 residual by construction.")
    print("Affine RMS below only measures servo non-linearity (how much affine fails).")
    print("Real accuracy depends on interpolation between control points.")
    print()
    print("Control point spread (want wide coverage of frame):")
    xs = samples[:, 0]
    ys = samples[:, 1]
    print(f"  X range: {xs.min():.0f} - {xs.max():.0f} px  (frame width 640)")
    print(f"  Y range: {ys.min():.0f} - {ys.max():.0f} px  (frame height 480)")
    gap_ok = (xs.max() - xs.min()) > 300 and (ys.max() - ys.min()) > 250
    print(f"  Coverage: {'OK' if gap_ok else 'POOR - add corner points further apart'}")
    print()
    print("Per-point affine deviation (how non-linear each point is vs global fit):")
    px_to_mm = 1200.0 * (1.0 / 320.0) * 0.577
    outliers = []
    for i, r in enumerate(residuals):
        dist = (r[0]**2 + r[1]**2)**0.5
        xy = samples[i, :2]
        flag = " <-- RECHECK" if dist > 15 else ""
        print(f"  Point {i+1} @ ({int(xy[0])},{int(xy[1])})  dist={dist:.1f}px  ~{dist*px_to_mm:.0f}mm{flag}")
        if dist > 15:
            outliers.append(i+1)
    if outliers:
        print()
        print(f"  Points {outliers} show high non-linearity.")
        print("  Options:")
        print("   a) Re-measure those points (K -> click -> nudge -> click)")
        print("   b) Add extra control points around them to tighten local interpolation")
    else:
        print()
        print("  All points look consistent - servo non-linearity is mild and well-distributed.")
else:
    print()
    print("AFFINE method active. Consider rerunning: python calibration_fit.py --method piecewise_linear")
    px_to_mm = 1200.0 * (1.0 / 320.0) * 0.577
    for i, r in enumerate(residuals):
        dist = (r[0]**2 + r[1]**2)**0.5
        xy = samples[i, :2]
        print(f"  Point {i+1} @ ({int(xy[0])},{int(xy[1])})  dist={dist:.1f}px  ~{dist*px_to_mm:.0f}mm")

r"""
SUPRA - camera calibration, task 4: estimate intrinsics from a capture session.

Reads the images saved by tools/capture_calibration.py (never modifies them),
detects the checkerboard, calibrates with OpenCV and writes a results folder:

    camera_intrinsics.json   camera matrix, distortion, uncertainties, metadata
    per_image_errors.csv     one row per image: used / rejected / excluded + why
    calibration_report.md    summary, quality checks, outlier review, caveats
    diagnostics\             corner overlays, coverage map, error chart,
                             undistortion sample, rejected-image previews

Outlier policy (conservative, never silent):
    Every valid view is used by default. Views whose RMS error is above
    max(2 x median, 0.5 px) are FLAGGED in the report and CSV. They are only
    removed if you pass --exclude-flagged (one round, at most 10 % of views;
    if more are flagged nothing is removed, because that points to a data
    problem). You can also exclude named images with --exclude. Both results
    are reported when anything is excluded.

Examples (PowerShell, from the project folder):
    python tools\run_calibration.py --session data\calibration\sessions\20261211_115747
    python tools\run_calibration.py --session <dir> --board data\calibration\boards\checkerboard_9x6_23mm_A4.json --output data\calibration\results\my_run
    python tools\run_calibration.py --help

Exit codes: 0 = calibration completed (read the quality status in the report);
2 = bad arguments or inputs; 3 = not enough usable images to calibrate.
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2              # noqa: E402
import numpy as np      # noqa: E402

from src.calibration import board as B            # noqa: E402
from src.calibration import solver as S           # noqa: E402
from src.calibration import intrinsics_io as IO   # noqa: E402

TOOL_VERSION = "tools/run_calibration.py v1"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
DEFAULT_BOARDS_DIR = os.path.join(REPO_ROOT, "data", "calibration", "boards")
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "data", "calibration", "results")

# Rejection reasons decided here (detection reasons come from board.py)
UNREADABLE = "unreadable_file"
DECODE_FAILED = "decode_failed"
WRONG_SIZE = "wrong_image_size"
MODIFIED = "modified_since_capture"
DUPLICATE = "duplicate_image"

CSV_FIELDS = ["filename", "status", "reason", "flagged_outlier", "rms_px",
              "max_px", "corners", "detector", "subpix_half_window",
              "min_corner_spacing_px", "orientation_fixed", "board_distance_m",
              "board_tilt_deg", "sha256", "notes"]


class UsageError(Exception):
    """Bad arguments or input folders (exit code 2)."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def find_board_spec(path):
    if path:
        return path
    if os.path.isdir(DEFAULT_BOARDS_DIR):
        specs = sorted(f for f in os.listdir(DEFAULT_BOARDS_DIR) if f.endswith(".json"))
        if len(specs) == 1:
            return os.path.join(DEFAULT_BOARDS_DIR, specs[0])
        if len(specs) > 1:
            raise UsageError("several board specs in data\\calibration\\boards: "
                             + ", ".join(specs) + ". Choose one with --board")
    raise UsageError("no board spec found; pass --board <path to board .json>")


def load_session(session_dir):
    """Image list, session.json (optional) and captures.csv hashes (optional)."""
    if not os.path.isdir(session_dir):
        raise UsageError(f"session folder not found: {session_dir}")
    images_dir = os.path.join(session_dir, "images")
    if not os.path.isdir(images_dir):
        raise UsageError(f"no 'images' folder inside {session_dir}")
    names = sorted(f for f in os.listdir(images_dir)
                   if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith("."))
    if not names:
        raise UsageError(f"no .jpg/.jpeg/.png images in {images_dir}")

    meta, hashes, notes = {}, {}, []
    sj = os.path.join(session_dir, "session.json")
    if os.path.isfile(sj):
        try:
            meta = IO.read_json(sj)
        except ValueError as exc:
            notes.append(f"session.json unreadable ({exc}); ignored")
    else:
        notes.append("no session.json; expected image size taken from the first image")
    cj = os.path.join(session_dir, "captures.csv")
    if os.path.isfile(cj):
        try:
            with open(cj, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("filename") and row.get("sha256"):
                        hashes[row["filename"]] = row["sha256"]
        except (OSError, csv.Error) as exc:
            notes.append(f"captures.csv unreadable ({exc}); integrity check skipped")
    else:
        notes.append("no captures.csv; file integrity check skipped")
    return images_dir, names, meta, hashes, notes


def prepare_output(path, session_dir):
    out = os.path.abspath(path)
    sess = os.path.abspath(session_dir)
    if out == sess or out.startswith(sess + os.sep):
        raise UsageError("the output folder must not be inside the session "
                         "folder (the captured images are never written to)")
    if os.path.exists(out):
        if not os.path.isdir(out):
            raise UsageError(f"output path exists and is a file: {out}")
        if os.listdir(out):
            raise UsageError(f"output folder is not empty: {out}\n"
                             f"Choose a new --output folder; results are never "
                             f"overwritten.")
    os.makedirs(os.path.join(out, "diagnostics"), exist_ok=True)
    return out


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_image(path):
    """(bytes, image or None, error). np.fromfile handles non-ASCII paths on Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        return None, None, str(exc)
    if data.size == 0:
        return b"", None, "empty file"
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return data.tobytes(), img, None


# ---------------------------------------------------------------------------
# Diagnostics drawing
# ---------------------------------------------------------------------------

def write_image(path, img, quality=92):
    ext = os.path.splitext(path)[1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if ok:
        buf.tofile(path)


def label(img, lines, color=(255, 255, 255), y0=28):
    y = y0
    for t in lines:
        cv2.putText(img, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        y += 30


def draw_view(img, detected, projected, title, arrow_scale=20.0):
    """Detected corners (green), reprojected (red), residual x arrow_scale (yellow)."""
    out = img.copy()
    for d, p in zip(detected.reshape(-1, 2), projected.reshape(-1, 2)):
        tip = d + (d - p) * arrow_scale
        cv2.line(out, tuple(np.round(d).astype(int)), tuple(np.round(tip).astype(int)),
                 (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(out, tuple(np.round(d).astype(int)), 4, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(out, tuple(np.round(p).astype(int)), (0, 0, 255),
                       cv2.MARKER_CROSS, 6, 1)
    c0 = tuple(np.round(detected.reshape(-1, 2)[0]).astype(int))
    cv2.putText(out, "origin", (c0[0] + 6, c0[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 0, 255), 1, cv2.LINE_AA)
    label(out, title + [f"green=detected  red=reprojected  yellow=error x{arrow_scale:g}"])
    return out


def draw_coverage(image_size, used_points, cov):
    w, h = image_size
    img = np.full((h, w, 3), 40, np.uint8)
    gc, gr = cov.grid
    for r in range(gr):
        for c in range(gc):
            x0, y0 = int(c * w / gc), int(r * h / gr)
            x1, y1 = int((c + 1) * w / gc), int((r + 1) * h / gr)
            color = (60, 90, 60) if cov.counts[r, c] else (40, 40, 110)
            cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (120, 120, 120), 1)
            cv2.putText(img, str(int(cov.counts[r, c])), (x0 + 6, y0 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    for pts in used_points:
        for x, y in np.asarray(pts).reshape(-1, 2):
            cv2.circle(img, (int(round(x)), int(round(y))), 2, (0, 255, 255), -1)
    label(img, [f"Corner coverage: {cov.fraction * 100:.0f}% of cells, "
                f"{cov.corner_cells_hit}/4 corner cells (red = no corners)"],
          y0=h - 16)
    return img


def draw_error_chart(names, errors, threshold, flagged_names, width=1280, height=420):
    img = np.full((height, width, 3), 255, np.uint8)
    n = len(errors)
    if n == 0:
        return img
    top = max(max(errors), threshold) * 1.15
    left, bottom, plot_h = 60, height - 70, height - 120
    bw = (width - left - 20) / n

    def y(v):
        return int(bottom - v / top * plot_h)

    for k, (nm, e) in enumerate(zip(names, errors)):
        x0 = int(left + k * bw + 1)
        x1 = int(left + (k + 1) * bw - 1)
        col = (60, 60, 220) if nm in flagged_names else (180, 120, 40)
        cv2.rectangle(img, (x0, y(e)), (x1, bottom), col, -1)
        if n <= 60 and k % max(1, n // 30) == 0:
            cv2.putText(img, os.path.splitext(nm)[0][-4:], (x0, bottom + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.line(img, (left, y(threshold)), (width - 20, y(threshold)), (0, 0, 255), 1)
    cv2.putText(img, f"review threshold {threshold:.2f} px", (left + 4, y(threshold) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.line(img, (left, bottom), (width - 20, bottom), (0, 0, 0), 1)
    cv2.line(img, (left, bottom), (left, bottom - plot_h), (0, 0, 0), 1)
    for v in np.linspace(0, top, 5):
        cv2.putText(img, f"{v:.2f}", (6, y(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "Per-image RMS reprojection error (px); red = flagged for review",
                (left, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def draw_undistort(img, K, dist, name):
    h, w = img.shape[:2]
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1.0, (w, h))
    und = cv2.undistort(img, K, dist, None, newK)
    a, b = img.copy(), und
    label(a, [f"{name}: original"])
    label(b, ["undistorted (alpha=1, black = outside original image)"])
    for x in range(0, w, w // 8):
        cv2.line(b, (x, 0), (x, h), (0, 255, 0), 1)
    for yy in range(0, h, h // 6):
        cv2.line(b, (0, yy), (w, yy), (0, 255, 0), 1)
    return np.hstack([a, b])


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def fmt(v, nd=3):
    return "" if v is None else f"{v:.{nd}f}"


def build_report(ctx):
    r = ctx["final"]
    L = []
    L.append("# SUPRA camera calibration report\n")
    L.append(f"- Date: {ctx['date']}")
    L.append(f"- Session: `{ctx['session_dir']}`")
    L.append(f"- Board: {ctx['spec'].cols_inner} x {ctx['spec'].rows_inner} inner corners, "
             f"measured square **{ctx['spec'].square_size_m * 1000:.4f} mm** "
             f"(nominal {ctx['spec'].square_size_mm_nominal} mm) from `{ctx['spec'].source}`")
    L.append(f"- Image size: {r.image_size[0]} x {r.image_size[1]} px")
    L.append(f"- Detector: {ctx['detector']}; distortion model: {r.model} "
             f"(OpenCV order k1, k2, p1, p2, k3)")
    L.append(f"- OpenCV {cv2.__version__}, NumPy {np.__version__}, Python {platform.python_version()}")
    L.append(f"- Images: {ctx['n_total']} found, {ctx['n_valid']} with a valid board, "
             f"{len(ctx['rejected'])} rejected, {len(ctx['excluded'])} excluded, "
             f"**{r.n_views} used**")
    st = ctx["ipwebcam"]
    if st:
        L.append(f"- IP Webcam at capture: video_size {st.get('video_size')}, "
                 f"focusmode **{st.get('focusmode')}**, zoom {st.get('zoom')}, "
                 f"quality {st.get('quality')}")
    L.append("")
    L.append(f"## Quality status: **{ctx['status']}** (provisional project criteria)\n")
    L.append("| Check | Value | Target | Result |")
    L.append("|---|---|---|---|")
    for c in ctx["checks"]:
        note = f" ({c.note})" if c.note and c.status != "PASS" else ""
        L.append(f"| {c.name} | {c.value} | {c.target} | {c.status}{note} |")
    L.append("")
    L.append("**Limits of this result:** a low reprojection error shows the model fits "
             "these images; it does not by itself prove the intrinsics are accurate. "
             "Still required: a held-out image check, a repeat calibration from an "
             "independent session, and a tape-measured distance check.")
    for w in ctx["warnings"]:
        L.append(f"\n> WARNING: {w}")
    L.append("")
    L.append("## Estimated intrinsics\n")
    sd = r.std_intrinsics
    L.append("| Parameter | Value | 1-sigma |")
    L.append("|---|---|---|")
    for n, v in (("fx", r.fx), ("fy", r.fy), ("cx", r.cx), ("cy", r.cy)):
        L.append(f"| {n} (px) | {v:.3f} | {fmt(sd.get(n))} |")
    for k, n in enumerate(S.DIST_NAMES):
        fixed = " (fixed)" if (n == "k3" and r.model == "k1k2p1p2") else ""
        L.append(f"| {n} | {r.dist_coeffs[k]:.6f}{fixed} | {fmt(sd.get(n), 6)} |")
    hfov = 2 * np.degrees(np.arctan(r.image_size[0] / (2 * r.fx)))
    vfov = 2 * np.degrees(np.arctan(r.image_size[1] / (2 * r.fy)))
    L.append(f"\nField of view (pinhole, from fx/fy): {hfov:.1f} deg horizontal, "
             f"{vfov:.1f} deg vertical.")
    L.append(f"\nOverall RMS reprojection error: **{r.rms_px:.4f} px** over "
             f"{r.n_points} corners. Per-view RMS: median "
             f"{np.median(r.per_view_rms_px):.3f}, max {r.per_view_rms_px.max():.3f} px.")
    if ctx["first"] is not r:
        f0 = ctx["first"]
        L.append("\n### Before exclusions (all valid views)\n")
        L.append(f"views {f0.n_views}, RMS {f0.rms_px:.4f} px, fx {f0.fx:.3f}, fy {f0.fy:.3f}, "
                 f"cx {f0.cx:.3f}, cy {f0.cy:.3f}, dist "
                 + ", ".join(f"{v:.5f}" for v in f0.dist_coeffs))
    L.append("\n## Outlier review\n")
    rv = ctx["review"]
    L.append(f"Rule: {rv.rule}.\n")
    L.append(f"Median view RMS {rv.median_rms_px:.3f} px, threshold {rv.threshold_px:.3f} px, "
             f"flagged: {', '.join(ctx['flagged_names']) or 'none'}.")
    if rv.too_many:
        L.append("\nMore than 10 % of views were flagged, so NONE were removed: this "
                 "points to a systematic problem (blur, board not flat, focus "
                 "changes), not to individual bad images.")
    elif ctx["flagged_names"] and not ctx["exclude_flagged"]:
        L.append("\nFlagged views were KEPT (default). Inspect their diagnostic images; "
                 "re-run with --exclude-flagged to compare.")
    if ctx["excluded"]:
        L.append("\nExcluded from the final solve:")
        for n, why in ctx["excluded"]:
            L.append(f"- {n}: {why}")
    L.append("\n## Rejected images\n")
    if ctx["rejected"]:
        L.append("| Image | Reason |")
        L.append("|---|---|")
        for n, why in ctx["rejected"]:
            L.append(f"| {n} | {why} |")
    else:
        L.append("None.")
    L.append("\n## View variety (final solve)\n")
    d = np.array(ctx["distances"]) if ctx["distances"] else np.array([np.nan])
    t = np.array(ctx["tilts"]) if ctx["tilts"] else np.array([np.nan])
    L.append(f"Board distance {np.nanmin(d):.2f} to {np.nanmax(d):.2f} m (median "
             f"{np.nanmedian(d):.2f}); tilt {np.nanmin(t):.0f} to {np.nanmax(t):.0f} deg "
             f"(median {np.nanmedian(t):.0f}).")
    cov = ctx["coverage"]
    L.append("\nCorners per coverage cell (rows top to bottom):\n")
    L.append("```")
    for row in cov.counts:
        L.append(" ".join(f"{int(v):5d}" for v in row))
    L.append("```")
    if ctx["session_notes"]:
        L.append("\n## Input notes\n")
        for n in ctx["session_notes"]:
            L.append(f"- {n}")
    L.append("\n## Files\n")
    L.append("- `camera_intrinsics.json`, `per_image_errors.csv`, `diagnostics/`")
    L.append(f"- Original images verified unchanged after the run: "
             f"{'yes' if ctx['originals_unchanged'] else 'NO - investigate'}")
    L.append("\n## Conventions\n")
    L.append("Image: u right, v down, pixels (OpenCV pixel-centre convention). Camera: "
             "+X right, +Y down, +Z along the optical axis, metres. Board: origin at "
             "the first inner corner (marked 'origin' in the overlays), X along a "
             "row, Y along a column, Z = 0 on the board. Intrinsics are valid only "
             "for this resolution, zoom and focus state.")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Calibrate the camera from a checkerboard capture session "
                    "(conventional OpenCV calibration).",
        epilog="Original images are only read, never modified. Results go to a "
               "new folder; an existing non-empty folder is refused.")
    p.add_argument("--session", required=True,
                   help="capture session folder (contains images\\, captures.csv, session.json)")
    p.add_argument("--board",
                   help="board spec JSON (default: the only .json in data\\calibration\\boards)")
    p.add_argument("--output",
                   help="results folder to create (default: "
                        "data\\calibration\\results\\<session>_<date_time>)")
    p.add_argument("--detector", choices=B.DETECTORS, default="classic",
                   help="classic = findChessboardCorners + cornerSubPix (default); "
                        "sb = findChessboardCornersSB")
    p.add_argument("--model", choices=list(S.MODELS), default="k1k2p1p2",
                   help="distortion model (default k1k2p1p2, k3 fixed at 0)")
    p.add_argument("--exclude", action="append", default=[], metavar="NAME",
                   help="leave this image out of the solve (repeatable or comma-separated)")
    p.add_argument("--exclude-flagged", action="store_true",
                   help="after review, re-solve without flagged views (one round, "
                        "at most 10%% of views)")
    p.add_argument("--no-overlays", action="store_true",
                   help="skip the per-image overlay images (other diagnostics are kept)")
    return p.parse_args(argv)


def run(args):
    session_dir = os.path.abspath(args.session)
    images_dir, names, meta, hashes, session_notes = load_session(session_dir)
    board_path = find_board_spec(args.board)
    try:
        spec = IO.load_board_spec(board_path)
    except B.BoardSpecError as exc:
        raise UsageError(f"board spec problem: {exc}")
    excludes = {n.strip() for e in args.exclude for n in e.split(",") if n.strip()}
    unknown = sorted(excludes - set(names))
    if unknown:
        raise UsageError("--exclude names not in the session: " + ", ".join(unknown))

    now = datetime.datetime.now()
    out_dir = args.output or os.path.join(
        DEFAULT_RESULTS_DIR, f"{os.path.basename(session_dir)}_{now:%Y%m%d_%H%M%S}")
    out_dir = prepare_output(out_dir, session_dir)
    diag_dir = os.path.join(out_dir, "diagnostics")

    expected = None
    if isinstance(meta.get("image_size"), list) and len(meta["image_size"]) == 2:
        expected = (int(meta["image_size"][0]), int(meta["image_size"][1]))
    ipw = meta.get("ipwebcam_settings_start") or {}
    if "unavailable" in ipw:
        ipw = {}

    print(f"Board: {spec.cols_inner} x {spec.rows_inner}, square "
          f"{spec.square_size_m * 1000:.4f} mm (measured)  [{board_path}]")
    print(f"Session: {session_dir}  ({len(names)} images)")

    rows, rejected, valid = {}, [], []          # valid: (name, corners, image)
    hashes_before, seen = {}, {}
    for name in names:
        path = os.path.join(images_dir, name)
        row = dict.fromkeys(CSV_FIELDS, "")
        row["filename"] = name
        rows[name] = row
        data, img, err = read_image(path)
        if err:
            rejected.append((name, f"{UNREADABLE}: {err}"))
            row.update(status="rejected", reason=UNREADABLE, notes=err)
            continue
        digest = sha256_bytes(data)
        hashes_before[name] = digest
        row["sha256"] = digest
        if name in hashes and hashes[name] != digest:
            rejected.append((name, MODIFIED))
            row.update(status="rejected", reason=MODIFIED,
                       notes="sha256 differs from captures.csv")
            continue
        if hashes and name not in hashes:
            row["notes"] = "not listed in captures.csv"
        if digest in seen:
            rejected.append((name, f"{DUPLICATE} of {seen[digest]}"))
            row.update(status="rejected", reason=DUPLICATE, notes=f"same bytes as {seen[digest]}")
            continue
        seen[digest] = name
        if img is None:
            rejected.append((name, DECODE_FAILED))
            row.update(status="rejected", reason=DECODE_FAILED)
            continue
        size = (img.shape[1], img.shape[0])
        if expected is None:
            expected = size
            session_notes.append(f"expected image size {size[0]}x{size[1]} taken from {name}")
        if size != expected:
            why = f"{WRONG_SIZE}: {size[0]}x{size[1]}, expected {expected[0]}x{expected[1]}"
            rejected.append((name, why))
            row.update(status="rejected", reason=WRONG_SIZE, notes=why)
            continue
        det = B.detect_corners(img, spec, args.detector)
        row.update(detector=det.detector,
                   subpix_half_window=det.subpix_half_window or "",
                   min_corner_spacing_px=fmt(det.min_corner_spacing_px, 1),
                   orientation_fixed=det.orientation_fixed if det.ok else "")
        if not det.ok:
            rejected.append((name, det.reason))
            row.update(status="rejected", reason=det.reason)
            if not args.no_overlays:
                prev = img.copy()
                label(prev, [f"{name}: REJECTED - {det.reason}"], color=(0, 0, 255))
                write_image(os.path.join(diag_dir, f"rejected_{os.path.splitext(name)[0]}.jpg"), prev)
            continue
        row["corners"] = len(det.corners)
        if det.notes:
            row["notes"] = "; ".join(filter(None, [row["notes"]] + det.notes))
        valid.append((name, det.corners, img))
        print(f"  {name}: board found (spacing {det.min_corner_spacing_px:.1f} px, "
              f"subpix window {det.subpix_half_window})")
    for name, why in rejected:
        print(f"  {name}: REJECTED - {why}")

    obj = spec.object_points()
    candidates = [v for v in valid if v[0] not in excludes]
    if len(candidates) < S.MIN_VIEWS_TO_SOLVE:
        msg = (f"only {len(candidates)} usable images (need at least "
               f"{S.MIN_VIEWS_TO_SOLVE}); nothing calibrated. See {out_dir}")
        write_csv(out_dir, names, rows)
        return 3, msg

    first = S.calibrate([obj] * len(candidates), [c for _, c, _ in candidates],
                        expected, args.model)
    review = S.review_outliers(first.per_view_rms_px)
    flagged_names = [candidates[k][0] for k in review.flagged]
    excluded = [(n, "excluded by --exclude") for n in sorted(excludes)]
    final, used = first, candidates
    if args.exclude_flagged and flagged_names and not review.too_many:
        used = [c for c in candidates if c[0] not in flagged_names]
        if len(used) >= S.MIN_VIEWS_TO_SOLVE:
            final = S.calibrate([obj] * len(used), [c for _, c, _ in used],
                                expected, args.model)
            excluded += [(n, f"flagged outlier (view RMS above {review.threshold_px:.3f} px), "
                             f"excluded by --exclude-flagged") for n in flagged_names]
        else:
            used = candidates

    # Per-image errors with the FINAL intrinsics (excluded views via solvePnP).
    K, dist = final.camera_matrix, final.dist_coeffs
    used_names = [u[0] for u in used]
    distances, tilts = [], []
    for name, corners, img in valid:
        row = rows[name]
        if name in used_names:
            k = used_names.index(name)
            rvec, tvec = final.rvecs[k], final.tvecs[k]
            res = S.view_residuals(obj, corners, K, dist, rvec, tvec)
            row["status"] = "used"
            dd, tt = S.view_geometry(rvec, tvec)
            distances.append(dd)
            tilts.append(tt)
        else:
            sol = S.solve_view(obj, corners, K, dist)
            if sol is None:
                row.update(status="excluded", reason="pose_failed")
                continue
            rvec, tvec, res = sol
            row["status"] = "excluded"
            row["reason"] = dict(excluded).get(name, "excluded")
            dd, tt = S.view_geometry(rvec, tvec)
        e = np.linalg.norm(res, axis=1)
        row.update(rms_px=fmt(S.rms(res), 4), max_px=fmt(float(e.max()), 4),
                   board_distance_m=fmt(dd, 3), board_tilt_deg=fmt(tt, 1),
                   flagged_outlier="yes" if name in flagged_names else "no")
        if not args.no_overlays:
            proj = corners - res.astype(np.float32)
            title = [f"{name}  RMS {S.rms(res):.3f} px  max {e.max():.3f} px  "
                     f"[{row['status']}{', FLAGGED' if name in flagged_names else ''}]"]
            write_image(os.path.join(diag_dir, f"corners_{os.path.splitext(name)[0]}.jpg"),
                        draw_view(img, corners, proj, title))

    used_points = [c for _, c, _ in used]
    checks = S.quality_checks(final, used_points)
    status = S.overall_status(checks)
    cov = S.coverage(used_points, final.image_size)

    warnings = []
    focus = str(ipw.get("focusmode", ""))
    if focus and focus not in ("off", "fixed", "infinity", "manual"):
        warnings.append(f"IP Webcam focus mode was '{focus}' during capture. The lens "
                        f"may have refocused between images, which changes the focal "
                        f"length; these intrinsics are provisional until repeated "
                        f"with focus locked.")
    if ipw.get("zoom") not in (None, "100"):
        warnings.append(f"zoom was {ipw.get('zoom')} (expected 100)")
    if meta.get("settings_changed_during_session"):
        warnings.append("IP Webcam settings changed during capture: "
                        + "; ".join(meta["settings_changed_during_session"]))

    # Diagnostics that do not depend on single images
    write_image(os.path.join(diag_dir, "coverage.png"),
                draw_coverage(final.image_size, used_points, cov))
    chart_names = [c[0] for c in candidates]
    chart_err = [float(rows[n]["rms_px"] or 0) for n in chart_names]
    write_image(os.path.join(diag_dir, "per_image_rms.png"),
                draw_error_chart(chart_names, chart_err, review.threshold_px, flagged_names))
    write_image(os.path.join(diag_dir, "undistort_sample.jpg"),
                draw_undistort(used[0][2], K, dist, used[0][0]))

    # Originals must be unchanged
    unchanged = True
    for name, digest in hashes_before.items():
        data, _, err = read_image(os.path.join(images_dir, name))
        if err or sha256_bytes(data) != digest:
            unchanged = False

    date = now.isoformat(timespec="seconds")
    metadata = {
        "calibration_date": date,
        "tool": TOOL_VERSION,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "session_dir": session_dir,
        "board": {"spec_file": spec.source,
                  "inner_corners_cols": spec.cols_inner,
                  "inner_corners_rows": spec.rows_inner,
                  "square_size_mm_measured": round(spec.square_size_m * 1000, 6),
                  "square_size_mm_nominal": spec.square_size_mm_nominal},
        "detector": args.detector,
        "images_found": len(names),
        "images_with_valid_board": len(valid),
        "images_used": final.n_views,
        "rejected_images": [{"filename": n, "reason": w} for n, w in rejected],
        "excluded_images": [{"filename": n, "reason": w} for n, w in excluded],
        "flagged_outliers": flagged_names,
        "outlier_rule": review.rule,
        "quality_status": status,
        "quality_checks": [c.__dict__ for c in checks],
        "warnings": warnings,
        "ipwebcam_settings_at_capture": {k: ipw.get(k) for k in
                                         ("video_size", "focusmode", "zoom", "quality",
                                          "orientation", "focal_length") if k in ipw},
        "originals_unchanged": unchanged,
    }
    IO.save_json(os.path.join(out_dir, "camera_intrinsics.json"),
                 IO.intrinsics_to_dict(final, metadata))
    write_csv(out_dir, names, rows)
    ctx = dict(date=date, session_dir=session_dir, spec=spec, detector=args.detector,
               n_total=len(names), n_valid=len(valid), rejected=rejected,
               excluded=excluded, final=final, first=first, review=review,
               flagged_names=flagged_names, exclude_flagged=args.exclude_flagged,
               checks=checks, status=status, warnings=warnings, ipwebcam=ipw,
               distances=distances, tilts=tilts, coverage=cov,
               session_notes=session_notes, originals_unchanged=unchanged)
    with open(os.path.join(out_dir, "calibration_report.md"), "w", encoding="utf-8") as f:
        f.write(build_report(ctx))

    print()
    print(f"Views used: {final.n_views}  rejected: {len(rejected)}  excluded: {len(excluded)}  "
          f"flagged: {len(flagged_names)}")
    print(f"fx {final.fx:.2f}  fy {final.fy:.2f}  cx {final.cx:.2f}  cy {final.cy:.2f}  "
          f"dist " + " ".join(f"{v:.5f}" for v in final.dist_coeffs))
    print(f"Overall RMS reprojection error: {final.rms_px:.4f} px")
    for c in checks:
        print(f"  [{c.status:4s}] {c.name}: {c.value} (target {c.target})")
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"Quality status: {status} (provisional criteria; not proof of accuracy)")
    print(f"Originals unchanged: {unchanged}")
    print(f"Results: {out_dir}")
    return 0, None


def write_csv(out_dir, names, rows):
    with open(os.path.join(out_dir, "per_image_errors.csv"), "w", newline="",
              encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        wr.writeheader()
        for n in names:
            wr.writerow(rows[n])


def main(argv=None):
    args = parse_args(argv)
    try:
        code, msg = run(args)
    except UsageError as exc:
        print(f"ERROR: {exc}")
        return 2
    except S.CalibrationError as exc:
        print(f"ERROR: calibration failed: {exc}")
        return 3
    if msg:
        print(f"ERROR: {msg}")
    return code


if __name__ == "__main__":
    sys.exit(main())

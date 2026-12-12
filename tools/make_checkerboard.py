"""
SUPRA - camera calibration, task 1: printable checkerboard target.

Writes a vector PDF of a checkerboard at exact physical size, plus a JSON
specification file that later calibration tools read. After printing and
measuring the board, the same script records the measured square size in the
JSON file. Calibration uses the MEASURED size, never the nominal one.

Standard library only (no OpenCV, no reportlab).

Generate (defaults: A4, 9 x 6 inner corners = 10 x 7 squares, 23 mm squares):
    python tools\\make_checkerboard.py
    python tools\\make_checkerboard.py --paper A3 --square-mm 33

Record the measurement after printing and mounting the board flat:
    python tools\\make_checkerboard.py --record data\\calibration\\boards\\checkerboard_9x6_23mm_A4.json --span-x-mm 184.0 --span-y-mm 115.0

"span-x" is the distance between the FIRST and LAST inner corner along the long
side (cols_inner - 1 squares). "span-y" is the same along the short side
(rows_inner - 1 squares). The script prints both nominal values.

Recording rules (v2):
  * Each span gives its own square size; the actual square size is the
    arithmetic mean of the two.
  * REJECTED if the two square sizes differ by more than 0.5 % (non-uniform
    printer scaling or a measuring mistake).
  * A uniformly scaled print (e.g. 5 % smaller from "fit to page") is ACCEPTED
    and recorded with a warning, because calibration uses the measured size.
    Only a difference above 20 % is rejected, as a probable unit/typing error.
  * Recording never touches the PDF. An existing measurement is replaced only
    with --force, and the old one is kept under "measurement_history".
  * Generating refuses to overwrite an existing PDF/spec unless --force.
"""

import argparse
import datetime
import json
import pathlib
import sys

GENERATOR = "tools/make_checkerboard.py v2"
SPEC_VERSION = 2   # v1 specs (no "spec_version" key) are read unchanged
MM_TO_PT = 72.0 / 25.4

# Portrait width x height in millimetres.
PAPERS = {
    "A4": (210.0, 297.0),
    "A3": (297.0, 420.0),
    "LETTER": (215.9, 279.4),
}

# Most printers cannot print in the outer ~5 mm of the page.
DEFAULT_MIN_MARGIN_MM = 8.0

# Measured x and y scale must agree this closely, otherwise the printer
# stretched the board in one direction and it must be reprinted.
MAX_XY_SCALE_DIFFERENCE = 0.005   # 0.5 %
# A uniformly scaled print is still a valid target: calibration uses the
# MEASURED square size. A difference from nominal larger than this is recorded
# with a warning (typically "fit to page" scaling), not rejected.
NOMINAL_WARNING_DIFFERENCE = 0.02   # 2 %
# Beyond this the numbers are almost certainly a typing or unit mistake
# (e.g. 17.5 entered in cm instead of 175 mm), so nothing is recorded.
MAX_PLAUSIBLE_DIFFERENCE = 0.20     # 20 %

AVERAGING_METHOD = ("arithmetic mean of the two independently calculated "
                    "square sizes: (span_x / (cols_inner - 1) + "
                    "span_y / (rows_inner - 1)) / 2")

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "calibration" / "boards"


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------

def compute_layout(cols_inner, rows_inner, square_mm, paper, min_margin_mm):
    """Return a dict describing the page and board geometry in millimetres.

    The board is centred. Orientation is chosen so the long side of the board
    lies along the long side of the paper. Raises ValueError if it cannot fit.
    """
    if cols_inner < 3 or rows_inner < 3:
        raise ValueError("need at least 3 x 3 inner corners")
    if cols_inner == rows_inner:
        raise ValueError("use different column and row counts so the board "
                         "orientation is unambiguous (e.g. 9 x 6)")
    if square_mm <= 0:
        raise ValueError("square size must be positive")

    squares_x = cols_inner + 1
    squares_y = rows_inner + 1
    board_w = squares_x * square_mm
    board_h = squares_y * square_mm

    short, long_ = PAPERS[paper]
    if board_w >= board_h:
        page_w, page_h, orientation = long_, short, "landscape"
    else:
        page_w, page_h, orientation = short, long_, "portrait"

    margin_x = (page_w - board_w) / 2.0
    margin_y = (page_h - board_h) / 2.0
    min_margin = min(margin_x, margin_y)
    if min_margin < min_margin_mm:
        raise ValueError(
            f"board {board_w:.1f} x {board_h:.1f} mm does not fit on {paper} "
            f"with a {min_margin_mm:.0f} mm printer margin "
            f"(margins would be {margin_x:.1f} / {margin_y:.1f} mm). "
            f"Use smaller squares or larger paper.")

    warnings = []
    # OpenCV's documentation recommends a white border of about one square
    # around a checkerboard for robust detection. The paper itself is white,
    # so the page margin counts as that border.
    if min_margin < square_mm:
        warnings.append(
            f"white border {min_margin:.1f} mm is narrower than one square "
            f"({square_mm:.1f} mm); detection may be less robust. "
            f"Keep extra white space around the board when mounting it.")

    return {
        "paper": paper,
        "orientation": orientation,
        "page_width_mm": page_w,
        "page_height_mm": page_h,
        "inner_corners_cols": cols_inner,
        "inner_corners_rows": rows_inner,
        "squares_cols": squares_x,
        "squares_rows": squares_y,
        "square_size_mm_nominal": square_mm,
        "board_width_mm": board_w,
        "board_height_mm": board_h,
        "margin_x_mm": margin_x,
        "margin_y_mm": margin_y,
        "nominal_span_x_mm": (cols_inner - 1) * square_mm,
        "nominal_span_y_mm": (rows_inner - 1) * square_mm,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# Minimal PDF writer (vector rectangles + one line of Helvetica text)
# --------------------------------------------------------------------------

def _pdf_escape(text):
    return (text.replace("\\", "\\\\").replace("(", "\\(")
            .replace(")", "\\)"))


def build_content_stream(lay):
    """PDF drawing commands. PDF origin is bottom-left, units are points."""
    s = lay["square_size_mm_nominal"]
    page_h = lay["page_height_mm"]
    mx, my = lay["margin_x_mm"], lay["margin_y_mm"]
    cmds = ["0 g"]  # black fill
    for r in range(lay["squares_rows"]):          # r = 0 is the TOP row
        for c in range(lay["squares_cols"]):
            if (r + c) % 2 != 0:
                continue                           # top-left square is black
            x = (mx + c * s) * MM_TO_PT
            y = (page_h - (my + (r + 1) * s)) * MM_TO_PT
            w = s * MM_TO_PT
            cmds.append(f"{x:.4f} {y:.4f} {w:.4f} {w:.4f} re")
    cmds.append("f")

    label = (f"SUPRA checkerboard  |  {lay['inner_corners_cols']} x "
             f"{lay['inner_corners_rows']} inner corners  |  square "
             f"{lay['square_size_mm_nominal']:.2f} mm (nominal)  |  "
             f"PRINT AT 100% / ACTUAL SIZE - NOT 'FIT TO PAGE'  |  "
             f"inner-corner span {lay['nominal_span_x_mm']:.1f} x "
             f"{lay['nominal_span_y_mm']:.1f} mm")
    font_pt = 6.5
    # Light grey, 5 mm above the bottom edge, well away from the board.
    tx = 10.0 * MM_TO_PT
    ty = 5.0 * MM_TO_PT
    cmds.append(f"BT /F1 {font_pt} Tf 0.55 g {tx:.2f} {ty:.2f} Td "
                f"({_pdf_escape(label)}) Tj ET")
    return ("\n".join(cmds) + "\n").encode("ascii")


def write_pdf(path, lay):
    content = build_content_stream(lay)
    w_pt = lay["page_width_mm"] * MM_TO_PT
    h_pt = lay["page_height_mm"] * MM_TO_PT
    objects = [
        # 1: catalog. PrintScaling /None asks the print dialog not to scale.
        b"<< /Type /Catalog /Pages 2 0 R "
        b"/ViewerPreferences << /PrintScaling /None >> >>",
        # 2: page tree
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        # 3: the page
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w_pt:.4f} {h_pt:.4f}] "
         f"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
         ).encode("ascii"),
        # 4: drawing commands
        (f"<< /Length {len(content)} >>\nstream\n".encode("ascii")
         + content + b"endstream"),
        # 5: built-in font
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("ascii")
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n").encode("ascii")
    path.write_bytes(bytes(out))


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def generate(args):
    try:
        lay = compute_layout(args.cols, args.rows, args.square_mm,
                             args.paper.upper(), args.min_margin_mm)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sq_txt = f"{args.square_mm:g}".replace(".", "p")
    stem = f"checkerboard_{args.cols}x{args.rows}_{sq_txt}mm_{lay['paper']}"
    pdf_path = out_dir / f"{stem}.pdf"
    json_path = out_dir / f"{stem}.json"

    if not args.force:
        if json_path.exists():
            try:
                old = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
            if old.get("square_size_mm_measured") is not None:
                print(f"ERROR: {json_path} already holds a recorded "
                      f"measurement.\nRefusing to overwrite it. Use --force "
                      f"only if you are printing a NEW board.")
                return 2
        if pdf_path.exists() or json_path.exists():
            print(f"ERROR: {pdf_path.name} / {json_path.name} already exist "
                  f"in {out_dir}.\nRefusing to overwrite the board you may "
                  f"already have printed. Use --force to regenerate it, or "
                  f"--out-dir for a different folder.")
            return 2

    write_pdf(pdf_path, lay)

    spec = {
        "type": "checkerboard",
        "spec_version": SPEC_VERSION,
        **{k: v for k, v in lay.items() if k != "warnings"},
        "square_size_mm_measured": None,
        "measurement": None,
        "pdf_file": pdf_path.name,
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "generator": GENERATOR,
        "notes": ("Calibration must use square_size_mm_measured. "
                  "Record it with --record after printing and mounting."),
    }
    json_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    print(f"Board:  {lay['inner_corners_cols']} x {lay['inner_corners_rows']} "
          f"inner corners ({lay['squares_cols']} x {lay['squares_rows']} "
          f"squares), nominal square {lay['square_size_mm_nominal']:.2f} mm")
    print(f"Page:   {lay['paper']} {lay['orientation']}, board "
          f"{lay['board_width_mm']:.1f} x {lay['board_height_mm']:.1f} mm, "
          f"white border {lay['margin_x_mm']:.1f} / {lay['margin_y_mm']:.1f} mm")
    for w in lay["warnings"]:
        print(f"WARNING: {w}")
    print(f"PDF:    {pdf_path}")
    print(f"Spec:   {json_path}")
    print()
    print("After printing at 100 % and mounting flat, measure between inner")
    print("corners (points where two black squares touch diagonally):")
    print(f"  span-x: first to last inner corner along the long side "
          f"= {lay['inner_corners_cols'] - 1} squares, nominal "
          f"{lay['nominal_span_x_mm']:.1f} mm")
    print(f"  span-y: first to last inner corner along the short side "
          f"= {lay['inner_corners_rows'] - 1} squares, nominal "
          f"{lay['nominal_span_y_mm']:.1f} mm")
    return 0


def evaluate_measurement(spec, span_x_mm, span_y_mm):
    """Check measured inner-corner spans against a board spec.

    Pure function (no file access), so it can be unit-tested. Returns a dict:
      square_from_x_mm, square_from_y_mm  square size implied by each span
      square_size_mm      actual square size (AVERAGING_METHOD)
      xy_difference       |sq_x - sq_y| / mean(sq_x, sq_y)
      nominal_difference  (actual - nominal) / nominal
      scale_factor        actual / nominal
      problems            reasons to reject (empty list = accept)
      warnings            accepted, but recorded and printed
    """
    nominal = float(spec["square_size_mm_nominal"])
    nx = int(spec["inner_corners_cols"]) - 1
    ny = int(spec["inner_corners_rows"]) - 1
    out = {
        "nominal_mm": nominal,
        "span_x_squares": nx,
        "span_y_squares": ny,
        "square_from_x_mm": None,
        "square_from_y_mm": None,
        "square_size_mm": None,
        "xy_difference": None,
        "nominal_difference": None,
        "scale_factor": None,
        "problems": [],
        "warnings": [],
    }
    if span_x_mm is None or span_y_mm is None or span_x_mm <= 0 or span_y_mm <= 0:
        out["problems"].append("both spans must be positive numbers in mm")
        return out

    sq_x = span_x_mm / nx
    sq_y = span_y_mm / ny
    actual = (sq_x + sq_y) / 2.0
    xy_diff = abs(sq_x - sq_y) / actual
    nom_diff = (actual - nominal) / nominal
    out.update(square_from_x_mm=sq_x, square_from_y_mm=sq_y,
               square_size_mm=actual, xy_difference=xy_diff,
               nominal_difference=nom_diff, scale_factor=actual / nominal)

    if xy_diff > MAX_XY_SCALE_DIFFERENCE:
        out["problems"].append(
            f"x and y scales differ by {xy_diff * 100:.2f} % (limit "
            f"{MAX_XY_SCALE_DIFFERENCE * 100:.1f} %): the printer stretched "
            f"the board, or a span was mis-measured. Re-measure; if it "
            f"persists, reprint")
    if abs(nom_diff) > MAX_PLAUSIBLE_DIFFERENCE:
        out["problems"].append(
            f"square size {actual:.3f} mm is {nom_diff * 100:+.1f} % from "
            f"nominal {nominal:.2f} mm - more than "
            f"{MAX_PLAUSIBLE_DIFFERENCE * 100:.0f} %, which suggests a unit "
            f"or typing mistake (spans must be in mm, between the first and "
            f"last INNER corners)")
    elif abs(nom_diff) > NOMINAL_WARNING_DIFFERENCE:
        direction = "smaller" if nom_diff < 0 else "larger"
        out["warnings"].append(
            f"Printed board is {abs(nom_diff) * 100:.1f} % {direction} than "
            f"the design (scale factor {actual / nominal:.4f}), probably "
            f"printer or 'fit to page' scaling. The board is still usable "
            f"because x/y scale is consistent, but calibration MUST use "
            f"square_size_mm_measured ({actual:.4f} mm), never the nominal "
            f"{nominal:.2f} mm.")
    return out


def record(args):
    json_path = pathlib.Path(args.record)
    if args.span_x_mm is None or args.span_y_mm is None:
        print("ERROR: --record needs both --span-x-mm and --span-y-mm")
        return 2
    try:
        spec = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"ERROR: cannot read {json_path}: {e}")
        return 2

    result = evaluate_measurement(spec, args.span_x_mm, args.span_y_mm)

    print(f"Square from span-x: {result['square_from_x_mm']:.4f} mm   "
          f"from span-y: {result['square_from_y_mm']:.4f} mm")
    if result["xy_difference"] is not None:
        print(f"x/y difference:     {result['xy_difference'] * 100:.2f} %  "
              f"(limit {MAX_XY_SCALE_DIFFERENCE * 100:.1f} %)")
        print(f"Actual square:      {result['square_size_mm']:.4f} mm  "
              f"({result['nominal_difference'] * 100:+.2f} % vs nominal "
              f"{result['nominal_mm']:.2f} mm, scale factor "
              f"{result['scale_factor']:.4f})")

    if result["problems"]:
        for p in result["problems"]:
            print(f"REJECTED: {p}")
        print("Nothing was recorded.")
        return 1

    old_measurement = spec.get("measurement")
    if spec.get("square_size_mm_measured") is not None and not args.force:
        print(f"ERROR: {json_path} already holds a measurement "
              f"({spec['square_size_mm_measured']} mm, recorded "
              f"{(old_measurement or {}).get('recorded', '?')}).\n"
              f"Nothing was changed. Use --force to replace it; the previous "
              f"measurement is then kept under 'measurement_history'.")
        return 2

    for w in result["warnings"]:
        print(f"WARNING: {w}")

    if old_measurement is not None:
        spec.setdefault("measurement_history", []).append(old_measurement)

    spec["square_size_mm_measured"] = round(result["square_size_mm"], 4)
    spec["measurement"] = {
        # v1 keys (unchanged meaning)
        "span_x_mm": args.span_x_mm,
        "span_x_squares": result["span_x_squares"],
        "span_y_mm": args.span_y_mm,
        "span_y_squares": result["span_y_squares"],
        "square_from_x_mm": round(result["square_from_x_mm"], 4),
        "square_from_y_mm": round(result["square_from_y_mm"], 4),
        "xy_difference_percent": round(result["xy_difference"] * 100, 3),
        "difference_from_nominal_percent":
            round(result["nominal_difference"] * 100, 3),
        "instrument": args.instrument,
        "mounting": args.mounting,
        "recorded": datetime.datetime.now().isoformat(timespec="seconds"),
        # added in v2
        "square_size_mm_nominal": result["nominal_mm"],
        "square_size_mm_actual": round(result["square_size_mm"], 4),
        "printed_scale_factor": round(result["scale_factor"], 5),
        "averaging_method": AVERAGING_METHOD,
        "method": ("Distance between the first and last inner corner "
                   "(points where two black squares touch diagonally), "
                   "measured along the long side (span_x) and the short side "
                   "(span_y) of the mounted board; square size = span / "
                   "number of squares spanned."),
        "max_xy_difference_percent": MAX_XY_SCALE_DIFFERENCE * 100,
        "warnings": result["warnings"],
        "recorded_by": GENERATOR,
    }
    spec["spec_version"] = SPEC_VERSION
    json_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"Recorded in {json_path}")
    print("The PDF was not modified.")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Generate a printable checkerboard, or record its "
                    "measured size.")
    p.add_argument("--cols", type=int, default=9,
                   help="inner corners along the long side (default 9)")
    p.add_argument("--rows", type=int, default=6,
                   help="inner corners along the short side (default 6)")
    p.add_argument("--square-mm", type=float, default=23.0,
                   help="nominal square size in mm (default 23)")
    p.add_argument("--paper", default="A4", choices=sorted(PAPERS) +
                   [k.lower() for k in PAPERS])
    p.add_argument("--min-margin-mm", type=float, default=DEFAULT_MIN_MARGIN_MM,
                   help="smallest allowed page margin (printer limit)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--force", action="store_true",
                   help="generate: overwrite an existing PDF/spec; "
                        "record: replace an existing measurement (old one "
                        "kept in measurement_history)")
    p.add_argument("--record", metavar="SPEC_JSON",
                   help="record measurements into this spec file")
    p.add_argument("--span-x-mm", type=float)
    p.add_argument("--span-y-mm", type=float)
    p.add_argument("--instrument", default="steel ruler",
                   help="what you measured with (stored in the spec)")
    p.add_argument("--mounting", default="",
                   help="how the board is mounted, e.g. 'glued to 5 mm foam board'")
    args = p.parse_args(argv)
    args.paper = args.paper.upper()
    return record(args) if args.record else generate(args)


if __name__ == "__main__":
    sys.exit(main())

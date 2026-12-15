# SUPRA-UAV ArUco Test Target (`DICT_4X4_50`, ID 3, 95 mm)

Print-ready ArUco validation target matching SUPRA-UAV's default detection and pose configuration (`DICT_4X4_50`, `marker_size_m = 0.095`).

## Files

- `aruco_4x4_50_id_3_95mm_A4.pdf` — Printable **A4 Portrait** (`210.0 mm × 297.0 mm`) PDF containing the exact OpenCV `DICT_4X4_50` Marker ID `3` (`borderBits=1`) scaled to **95.0 mm × 95.0 mm** and centered on the page with white quiet zones (`57.5 mm` left/right, `101.0 mm` top/bottom). **Use this PDF for printing.**
- `aruco_4x4_50_id_3_95mm_preview.png` — `1900 × 1900 px` lossless PNG preview (`1140 × 1140 px` marker centered inside a `380 px` white quiet zone on all four sides, tagged at `12000 px/m` = `304.8 DPI`). For visual inspection and digital detection checks; do not print the PNG directly unless your print software preserves `304.8 DPI` scale.

## Printing at 100% Scale

1. Open `aruco_4x4_50_id_3_95mm_A4.pdf` in Adobe Acrobat Reader, Chrome, Edge, or your OS PDF viewer.
2. Select **A4** paper (`210 × 297 mm`), **Portrait** orientation.
3. Set page scaling to **Actual Size** or **100%** (or **Custom Scale: 100%**).
   - Although the PDF requests `/PrintScaling /None`, many print dialogs default to shrinking pages unless explicitly overridden.
   - Make sure **Fit to Page**, **Fit to Printable Area**, and **Shrink oversized pages** are **unchecked / disabled**.
4. Print on matte white A4 paper (to minimize specular glare) and mount the sheet flat onto a rigid backing (e.g., foam board or stiff cardboard) before testing.

## Verifying Physical Dimensions with a Ruler

Measure the **outer black square** (from outer black edge to outer black edge — do not include the white quiet zone):

1. **Width (horizontal):** measure across the top and bottom outer black edges. Both should read **95.0 mm** (`9.5 cm`).
2. **Height (vertical):** measure across the left and right outer black edges. Both should read **95.0 mm** (`9.5 cm`).
3. **Squareness (optional):** measure both diagonals from outer black corner to opposite outer black corner; both should read **~134.4 mm** (`95 × √2 ≈ 134.35 mm`) and match within `≤ 0.5 mm`.
4. **Quiet zone:** confirm clean, unmarked white paper surrounds all four sides of the black square (`57.5 mm` on left/right and `101.0 mm` on top/bottom on the uncropped A4 sheet). OpenCV's detector requires a white border around the marker; do not trim the white border off.

If the measured marker differs from `95.0 mm` (for example, `~90 mm` due to ~95% "Fit to Page" scaling), adjust your printer dialog and **reprint at 100% / Actual Size**. If you proceed with pose estimation using a uniformly scaled print, update the configured marker size in metres to match your ruler measurement.

## Validating Detection in SUPRA-UAV

Point the configured camera stream at the flat-mounted marker under even lighting and run either:

```powershell
python tools\aruco_live.py --dictionary DICT_4X4_50 --ids 3
```

(Add `--calibration <path-to-camera_intrinsics.json> --marker-size 0.095` when testing camera-relative pose estimation.)

Or start the vision pipeline from the SUPRA-UAV dashboard using the default settings (`DICT_4X4_50`, `0.095 m`), and verify that **Marker ID 3** is detected consistently with corner 0 (red) on the marker's top-left corner.

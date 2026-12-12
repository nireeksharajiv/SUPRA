# SUPRA camera calibration report

- Date: 2026-12-11T12:23:09
- Session: `C:\Users\HP-VICTUS\Desktop\SUPRA\data\calibration\sessions\20261211_115747`
- Board: 9 x 6 inner corners, measured square **21.8375 mm** (nominal 23.0 mm) from `C:\Users\HP-VICTUS\Desktop\SUPRA\data\calibration\boards\checkerboard_9x6_23mm_A4.json`
- Image size: 1280 x 720 px
- Detector: classic; distortion model: k1k2p1p2 (OpenCV order k1, k2, p1, p2, k3)
- OpenCV 5.1.0, NumPy 2.5.5, Python 3.13.15
- Images: 45 found, 45 with a valid board, 0 rejected, 0 excluded, **45 used**
- IP Webcam at capture: video_size 1280x720, focusmode **continuous-picture**, zoom 100, quality 49

## Quality status: **FAIL** (provisional project criteria)

| Check | Value | Target | Result |
|---|---|---|---|
| views used | 45 | >= 25 | PASS |
| overall RMS reprojection error | 0.253 px | <= 0.5 px | PASS |
| sigma(fx) / fx | 0.146 % | <= 0.5 % | PASS |
| sigma(fy) / fy | 0.148 % | <= 0.5 % | PASS |
| sigma(cx) | 1.28 px | <= 2.0 px | PASS |
| sigma(cy) | 0.95 px | <= 2.0 px | PASS |
| image coverage (6 x 4 cells) | 38 % of cells, 0/4 corner cells | >= 80 % and 4/4 corner cells | FAIL (distortion is weakly constrained where no corners were observed) |
| fx / fy | 1.0020 | within 1 % of 1 | PASS |
| principal point offset from image centre | 5.7 % of image size | <= 5 % | WARN |

**Limits of this result:** a low reprojection error shows the model fits these images; it does not by itself prove the intrinsics are accurate. Still required: a held-out image check, a repeat calibration from an independent session, and a tape-measured distance check.

> WARNING: IP Webcam focus mode was 'continuous-picture' during capture. The lens may have refocused between images, which changes the focal length; these intrinsics are provisional until repeated with focus locked.

## Estimated intrinsics

| Parameter | Value | 1-sigma |
|---|---|---|
| fx (px) | 946.392 | 1.379 |
| fy (px) | 944.493 | 1.399 |
| cx (px) | 603.685 | 1.280 |
| cy (px) | 400.644 | 0.947 |
| k1 | 0.268798 | 0.004229 |
| k2 | -0.743541 | 0.020068 |
| p1 | 0.012808 | 0.000503 |
| p2 | -0.009309 | 0.000766 |
| k3 | 0.000000 (fixed) | 0.000000 |

Field of view (pinhole, from fx/fy): 68.1 deg horizontal, 41.7 deg vertical.

Overall RMS reprojection error: **0.2528 px** over 2430 corners. Per-view RMS: median 0.167, max 0.648 px.

## Outlier review

Rule: flag a view if its RMS > max(2.0 x median view RMS, 0.5 px); exclusion only on request, one round, at most 10% of views.

Median view RMS 0.167 px, threshold 0.500 px, flagged: calib_0016.jpg.

Flagged views were KEPT (default). Inspect their diagnostic images; re-run with --exclude-flagged to compare.

## Rejected images

None.

## View variety (final solve)

Board distance 0.39 to 0.95 m (median 0.60); tilt 2 to 50 deg (median 17).

Corners per coverage cell (rows top to bottom):

```
    0     0     5     0     0     0
    0     2   444   741    85     0
    0     2   394   709    48     0
    0     0     0     0     0     0
```

## Files

- `camera_intrinsics.json`, `per_image_errors.csv`, `diagnostics/`
- Original images verified unchanged after the run: yes

## Conventions

Image: u right, v down, pixels (OpenCV pixel-centre convention). Camera: +X right, +Y down, +Z along the optical axis, metres. Board: origin at the first inner corner (marked 'origin' in the overlays), X along a row, Y along a column, Z = 0 on the board. Intrinsics are valid only for this resolution, zoom and focus state.

# SUPRA camera calibration report

- Date: 2026-12-11T14:51:52
- Session: `C:\Users\HP-VICTUS\Desktop\SUPRA\data\calibration\sessions\20261211_143955`
- Board: 9 x 6 inner corners, measured square **21.8375 mm** (nominal 23.0 mm) from `C:\Users\HP-VICTUS\Desktop\SUPRA\data\calibration\boards\checkerboard_9x6_23mm_A4.json`
- Image size: 1280 x 720 px
- Detector: classic; distortion model: k1k2p1p2 (OpenCV order k1, k2, p1, p2, k3)
- OpenCV 5.1.0, NumPy 2.5.5, Python 3.13.15
- Images: 68 found, 68 with a valid board, 0 rejected, 0 excluded, **68 used**
- IP Webcam at capture: video_size 1280x720, focusmode **continuous-picture**, zoom 100, quality 49

## Quality status: **FAIL** (provisional project criteria)

| Check | Value | Target | Result |
|---|---|---|---|
| views used | 68 | >= 25 | PASS |
| overall RMS reprojection error | 1.510 px | <= 0.5 px | FAIL |
| sigma(fx) / fx | 0.347 % | <= 0.5 % | PASS |
| sigma(fy) / fy | 0.329 % | <= 0.5 % | PASS |
| sigma(cx) | 1.24 px | <= 2.0 px | PASS |
| sigma(cy) | 1.46 px | <= 2.0 px | PASS |
| image coverage (6 x 4 cells) | 100 % of cells, 4/4 corner cells | >= 80 % and 4/4 corner cells | PASS |
| fx / fy | 0.9992 | within 1 % of 1 | PASS |
| principal point offset from image centre | 0.5 % of image size | <= 5 % | PASS |

**Limits of this result:** a low reprojection error shows the model fits these images; it does not by itself prove the intrinsics are accurate. Still required: a held-out image check, a repeat calibration from an independent session, and a tape-measured distance check.

> WARNING: IP Webcam focus mode was 'continuous-picture' during capture. The lens may have refocused between images, which changes the focal length; these intrinsics are provisional until repeated with focus locked.

## Estimated intrinsics

| Parameter | Value | 1-sigma |
|---|---|---|
| fx (px) | 844.260 | 2.932 |
| fy (px) | 844.940 | 2.783 |
| cx (px) | 634.216 | 1.242 |
| cy (px) | 362.781 | 1.459 |
| k1 | 0.048550 | 0.003634 |
| k2 | -0.260411 | 0.007627 |
| p1 | -0.003274 | 0.000440 |
| p2 | 0.004477 | 0.000393 |
| k3 | 0.000000 (fixed) | 0.000000 |

Field of view (pinhole, from fx/fy): 74.3 deg horizontal, 46.2 deg vertical.

Overall RMS reprojection error: **1.5100 px** over 3672 corners. Per-view RMS: median 1.243, max 3.234 px.

## Outlier review

Rule: flag a view if its RMS > max(2.0 x median view RMS, 0.5 px); exclusion only on request, one round, at most 10% of views.

Median view RMS 1.243 px, threshold 2.486 px, flagged: calib_0035.jpg, calib_0065.jpg, calib_0066.jpg, calib_0067.jpg.

Flagged views were KEPT (default). Inspect their diagnostic images; re-run with --exclude-flagged to compare.

## Rejected images

None.

## View variety (final solve)

Board distance 0.24 to 0.52 m (median 0.33); tilt 2 to 45 deg (median 18).

Corners per coverage cell (rows top to bottom):

```
    3    13    37    43    34    15
   31   256   472   458   267    63
   37   332   537   496   277    84
   10    49    55    50    39    14
```

## Files

- `camera_intrinsics.json`, `per_image_errors.csv`, `diagnostics/`
- Original images verified unchanged after the run: yes

## Conventions

Image: u right, v down, pixels (OpenCV pixel-centre convention). Camera: +X right, +Y down, +Z along the optical axis, metres. Board: origin at the first inner corner (marked 'origin' in the overlays), X along a row, Y along a column, Z = 0 on the board. Intrinsics are valid only for this resolution, zoom and focus state.

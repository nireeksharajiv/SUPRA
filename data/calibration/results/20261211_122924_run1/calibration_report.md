# SUPRA camera calibration report

- Date: 2026-12-11T12:37:27
- Session: `C:\Users\HP-VICTUS\Desktop\SUPRA\data\calibration\sessions\20261211_122924`
- Board: 9 x 6 inner corners, measured square **21.8375 mm** (nominal 23.0 mm) from `C:\Users\HP-VICTUS\Desktop\SUPRA\data\calibration\boards\checkerboard_9x6_23mm_A4.json`
- Image size: 1280 x 720 px
- Detector: classic; distortion model: k1k2p1p2 (OpenCV order k1, k2, p1, p2, k3)
- OpenCV 5.1.0, NumPy 2.5.5, Python 3.13.15
- Images: 50 found, 50 with a valid board, 0 rejected, 0 excluded, **50 used**
- IP Webcam at capture: video_size 1280x720, focusmode **continuous-picture**, zoom 100, quality 49

## Quality status: **FAIL** (provisional project criteria)

| Check | Value | Target | Result |
|---|---|---|---|
| views used | 50 | >= 25 | PASS |
| overall RMS reprojection error | 0.363 px | <= 0.5 px | PASS |
| sigma(fx) / fx | 0.119 % | <= 0.5 % | PASS |
| sigma(fy) / fy | 0.118 % | <= 0.5 % | PASS |
| sigma(cx) | 1.24 px | <= 2.0 px | PASS |
| sigma(cy) | 0.94 px | <= 2.0 px | PASS |
| image coverage (6 x 4 cells) | 58 % of cells, 0/4 corner cells | >= 80 % and 4/4 corner cells | FAIL (distortion is weakly constrained where no corners were observed) |
| fx / fy | 1.0021 | within 1 % of 1 | PASS |
| principal point offset from image centre | 2.4 % of image size | <= 5 % | PASS |

**Limits of this result:** a low reprojection error shows the model fits these images; it does not by itself prove the intrinsics are accurate. Still required: a held-out image check, a repeat calibration from an independent session, and a tape-measured distance check.

> WARNING: IP Webcam focus mode was 'continuous-picture' during capture. The lens may have refocused between images, which changes the focal length; these intrinsics are provisional until repeated with focus locked.

## Estimated intrinsics

| Parameter | Value | 1-sigma |
|---|---|---|
| fx (px) | 929.130 | 1.102 |
| fy (px) | 927.186 | 1.093 |
| cx (px) | 617.222 | 1.235 |
| cy (px) | 376.937 | 0.939 |
| k1 | 0.235525 | 0.003642 |
| k2 | -0.635376 | 0.014502 |
| p1 | 0.001859 | 0.000402 |
| p2 | -0.006070 | 0.000698 |
| k3 | 0.000000 (fixed) | 0.000000 |

Field of view (pinhole, from fx/fy): 69.1 deg horizontal, 42.4 deg vertical.

Overall RMS reprojection error: **0.3634 px** over 2700 corners. Per-view RMS: median 0.333, max 0.688 px.

## Outlier review

Rule: flag a view if its RMS > max(2.0 x median view RMS, 0.5 px); exclusion only on request, one round, at most 10% of views.

Median view RMS 0.333 px, threshold 0.667 px, flagged: calib_0009.jpg.

Flagged views were KEPT (default). Inspect their diagnostic images; re-run with --exclude-flagged to compare.

## Rejected images

None.

## View variety (final solve)

Board distance 0.32 to 0.82 m (median 0.49); tilt 2 to 50 deg (median 24).

Corners per coverage cell (rows top to bottom):

```
    0     0    26    44    31     0
    0     2   301   969   342     0
    0     3   155   602   205     1
    0     0     0     9    10     0
```

## Files

- `camera_intrinsics.json`, `per_image_errors.csv`, `diagnostics/`
- Original images verified unchanged after the run: yes

## Conventions

Image: u right, v down, pixels (OpenCV pixel-centre convention). Camera: +X right, +Y down, +Z along the optical axis, metres. Board: origin at the first inner corner (marked 'origin' in the overlays), X along a row, Y along a column, Z = 0 on the board. Intrinsics are valid only for this resolution, zoom and focus state.

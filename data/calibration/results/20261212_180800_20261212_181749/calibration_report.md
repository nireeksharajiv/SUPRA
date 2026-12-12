# SUPRA camera calibration report

- Date: 2026-12-12T18:17:49
- Session: `C:\Users\HP-VICTUS\Desktop\SUPRA\data\calibration\sessions\20261212_180800`
- Board: 9 x 6 inner corners, measured square **21.8375 mm** (nominal 23.0 mm) from `C:\Users\HP-VICTUS\Desktop\SUPRA\data\calibration\boards\checkerboard_9x6_23mm_A4.json`
- Image size: 1280 x 720 px
- Detector: classic; distortion model: k1k2p1p2 (OpenCV order k1, k2, p1, p2, k3)
- OpenCV 5.1.0, NumPy 2.5.5, Python 3.13.15
- Images: 52 found, 52 with a valid board, 0 rejected, 0 excluded, **52 used**
- IP Webcam at capture: video_size 1280x720, focusmode **continuous-picture**, zoom 100, quality 49

## Quality status: **FAIL** (provisional project criteria)

| Check | Value | Target | Result |
|---|---|---|---|
| views used | 52 | >= 25 | PASS |
| overall RMS reprojection error | 0.539 px | <= 0.5 px | FAIL |
| sigma(fx) / fx | 0.228 % | <= 0.5 % | PASS |
| sigma(fy) / fy | 0.224 % | <= 0.5 % | PASS |
| sigma(cx) | 0.99 px | <= 2.0 px | PASS |
| sigma(cy) | 1.39 px | <= 2.0 px | PASS |
| image coverage (6 x 4 cells) | 100 % of cells, 4/4 corner cells | >= 80 % and 4/4 corner cells | PASS |
| fx / fy | 1.0009 | within 1 % of 1 | PASS |
| principal point offset from image centre | 2.0 % of image size | <= 5 % | PASS |

**Limits of this result:** a low reprojection error shows the model fits these images; it does not by itself prove the intrinsics are accurate. Still required: a held-out image check, a repeat calibration from an independent session, and a tape-measured distance check.

> WARNING: IP Webcam focus mode was 'continuous-picture' during capture. The lens may have refocused between images, which changes the focal length; these intrinsics are provisional until repeated with focus locked.

## Estimated intrinsics

| Parameter | Value | 1-sigma |
|---|---|---|
| fx (px) | 953.240 | 2.171 |
| fy (px) | 952.379 | 2.131 |
| cx (px) | 634.094 | 0.987 |
| cy (px) | 374.102 | 1.387 |
| k1 | 0.122849 | 0.003120 |
| k2 | -0.271624 | 0.005665 |
| p1 | -0.000392 | 0.000406 |
| p2 | 0.003346 | 0.000262 |
| k3 | 0.000000 (fixed) | 0.000000 |

Field of view (pinhole, from fx/fy): 67.8 deg horizontal, 41.4 deg vertical.

Overall RMS reprojection error: **0.5389 px** over 2808 corners. Per-view RMS: median 0.524, max 0.836 px.

## Outlier review

Rule: flag a view if its RMS > max(2.0 x median view RMS, 0.5 px); exclusion only on request, one round, at most 10% of views.

Median view RMS 0.524 px, threshold 1.048 px, flagged: none.

## Rejected images

None.

## View variety (final solve)

Board distance 0.30 to 0.80 m (median 0.52); tilt 2 to 48 deg (median 19).

Corners per coverage cell (rows top to bottom):

```
   17    26    24    30    44    23
   98   190   188   214   360   238
   87   196   173   197   301   178
   19    39    46    48    48    24
```

## Files

- `camera_intrinsics.json`, `per_image_errors.csv`, `diagnostics/`
- Original images verified unchanged after the run: yes

## Conventions

Image: u right, v down, pixels (OpenCV pixel-centre convention). Camera: +X right, +Y down, +Z along the optical axis, metres. Board: origin at the first inner corner (marked 'origin' in the overlays), X along a row, Y along a column, Z = 0 on the board. Intrinsics are valid only for this resolution, zoom and focus state.

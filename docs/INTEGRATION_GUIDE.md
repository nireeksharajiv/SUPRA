# SUPRA Python Integration Guide

This guide covers the in-process Python runtime. It does not add an HTTP API,
GPS receiver, Android changes, or a frontend.

## Architecture

`tools/run_supra.py` starts `supra_core.integration.runtime.SupraRuntime`.
The runtime owns one `IMUTelemetryService` and injects that same object into
`tools.imu_receiver.serve_receiver`. The receiver remains an asynchronous
WebSocket server on port 8765 and keeps the Android packet schema and raw CSV
columns unchanged.

The existing `src.video.stream_reader.StreamReader` reads MJPEG on its own
thread and retains only its newest frame. The runtime consumes that slot on a
separate thread, decodes the frame, and calls the existing ArUco detector and
pose estimator. The optional existing `ml.video_worker.SUPRAVideoWorker` has a
separate worker thread and also reads the newest-frame slot; it does not make a
frame queue or block camera acquisition. Runtime state is protected by
`IntegrationState` and returned as defensive, JSON-friendly copies.

Android timestamps remain monotonic nanoseconds since phone boot. Camera arrival timestamps are laptop
read-completion times and are not camera capture timestamps.

## Dependencies

From the repository root in PowerShell:

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` contains the WebSocket, NumPy and OpenCV contrib packages
used by the current runtime. The tested environment was Python 3.13.15,
websockets 17.4, NumPy 2.5.5 and OpenCV contrib 5.1.0.95. For tests, install
the development requirement with `python -m pip install -r requirements-dev.txt`.

ML is optional and disabled by default. The current environment does not have
PyTorch, torchvision, or Pillow installed. Install compatible versions for
your Python and CPU/GPU setup before using `--enable-ml`; see the official
[PyTorch install selector](https://pytorch.org/get-started/locally/). The default
E2A fold-5 checkpoint resolved by `ml.inference` is:

```text
C:\SUPRA_DATASET\models\solnet_binary\e2a_lighting_colour_groupkfold\fold_05\solnet_binary_fold_05_best.pth
```

Override it with `SUPRA_SOLNET_BINARY_MODEL_PATH` if needed. No untrained
fallback is used for the binary classifier.

## Camera and calibration configuration

The camera URL is loaded from [stream_config.json](../config/stream_config.json)
unless `--camera-url` is supplied. The current local value is
`http://192.168.1.16:8080/video`; set it to the IP Webcam address reachable
from this laptop if that address changes. No URL is embedded in the runtime.

The default camera intrinsics file is:

```text
data/calibration/results/20261212_180800_20261212_181749/camera_intrinsics.json
```

That calibration is marked FAIL (about 0.539 px reprojection RMS versus the
0.5 px acceptance threshold). Without `--allow-provisional`, marker detection
continues but pose estimation reports that provisional calibration was refused.
For development, explicitly add `--allow-provisional`; each returned pose
still reports `calibration_accepted: false`. Image-size mismatches are refused,
not rescaled. Marker side length defaults to 0.095 m and marker ID defaults to
2; use `--marker-size-m` and `--marker-ids` to configure them.

## Launch

From `C:\Users\HP-VICTUS\Desktop\SUPRA`:

```powershell
python tools/run_supra.py --allow-provisional
```

The command enables IMU and camera processing, explicitly allows the current
provisional calibration, and leaves ML disabled. Add `--enable-ml` to attempt
experimental binary clean/dirty SolNet inference. It does not claim to detect
damage as a separate class. ML loading or inference errors are exposed in state
and do not stop the camera or IMU components.

Useful options:

```powershell
python tools/run_supra.py --help
python tools/run_supra.py --no-imu --allow-provisional
python tools/run_supra.py --camera-url http://192.168.1.16:8080/video --marker-ids 2,3 --allow-provisional
python tools/run_supra.py --enable-ml --inference-interval 1.5 --allow-provisional
```

`--no-camera` and `--no-imu` disable those components independently. Startup
failures are recorded per component, allowing unrelated components to continue.
Press Ctrl+C to stop the runtime; the receiver closes its CSV, and the camera
reader and worker threads are asked to stop.

## Connect and verify the Android IMU

With the Android phone connected by USB and USB debugging enabled, run:

```powershell
adb devices
adb reverse tcp:8765 tcp:8765
```

The Android app should continue connecting to `ws://127.0.0.1:8765`. The
receiver binds on `0.0.0.0:8765`; no Android packet changes are needed. On
startup, look for `Listening on ws://0.0.0.0:8765`. After connection, receiver
logs include packet sequence and raw sensor values. CSV files are created in
`data/logs/imu/`. The runtime snapshot reports connection, freshness, last
packet age and raw/calibrated values. Freshness uses receiver-side monotonic
time; Android sensor timestamps are preserved separately and never treated as
UTC.

## Verify camera and ArUco

Look for `Camera pipeline started` and the stream reader's `Connected` message.
The integration snapshot exposes stream state, connection, received and
processing FPS, frame counts, skipped-frame count, latest marker IDs/corners,
and detector latency. A processed frame with no markers is represented by
`detected: false` and an empty marker list. StreamReader statistics include
reconnects, errors, and its bounded latest-frame buffer size.

Camera, ArUco and valid-pose freshness use monotonic update times. Their
defaults are 1.0 second each and can be changed with
`camera_frame_stale_after_seconds`, `aruco_stale_after_seconds`, and
`pose_stale_after_seconds` when constructing `SupraRuntime`. Snapshots expose
`*_age_ms`, `stale`, and `live` fields. `aruco.detected` and
`pose.current_markers` describe live data only; `detected_last_frame`,
`aruco.markers`, and `pose.last_valid_markers` retain diagnostics after a
disconnect. Treat pose coordinates as live only when `pose.live` is true.

Pose entries are camera-relative (X right, Y down, Z forward; metres), never
global UAV position. Invalid pose statuses and reprojection errors remain
available in the snapshot. Provisional poses remain explicitly unaccepted.

## Enable ML

Install compatible PyTorch, torchvision and Pillow first, then run:

```powershell
python tools/run_supra.py --enable-ml --allow-provisional
```

The current interpreter is Python 3.13.15; PyTorch, torchvision and Pillow are
not installed. The selected E2A fold-5 checkpoint is present and is about
6.2 MB. C: currently has about 233 GiB free, but no ML packages were installed
because their Python/CUDA build and package footprint were not being validated
in this code-only pass. CPU runtime and latency must be measured when compatible
packages are available; the worker is limited to one inference per second by
default and is isolated from frame acquisition.

The runtime uses `SolNetBinaryClassifier` and the repository's existing
preprocessing and worker. Results include the experimental binary prediction,
confidence, latency, frame sequence, timestamp and stale status. A model load
failure is visible at `snapshot["components"]["ml"]` and does not terminate
other services. Predictions are experimental inspection hints, not validated
inspection results.

## Inspect shared state and backend integration

The supported interface is in-process:

```python
from supra_core.integration.runtime import SupraRuntime

runtime = SupraRuntime(enable_imu=True, enable_camera=True,
                       allow_provisional=True)
await runtime.start()
snapshot = runtime.get_system_snapshot()
imu = runtime.get_imu_snapshot()
camera = runtime.get_camera_status()
detections = runtime.get_latest_detections()
poses = runtime.get_latest_pose()
ml = runtime.get_latest_ml_result()
```

Call `await runtime.stop()` during application shutdown. The snapshot includes
component health/errors, IMU, camera, ArUco detections, poses and ML state.
`IntegrationState` returns defensive copies.

Python objects are not shared between separate processes. The future FastAPI
backend can consume this interface by owning `SupraRuntime` in its application
lifespan and calling these methods from its routes. If the backend must remain
a separate process from `tools/run_supra.py`, the team must agree on an IPC
contract (for example a local service or message transport); this integration
does not invent or expose a second network API.

## GPS contract v1 (documentation only)

GPS remains owned by the GPS teammate. Acquisition and a runtime publication
method are not implemented here. This versioned JSON object is the contract
the adapter should emit; a receiver with no current fix still emits the full
object with nullable measurement fields:

```json
{
  "schema_version": "supra.gps.fix.v1",
  "enabled": true,
  "connected": true,
  "fix_status": "3d",
  "fix_valid": true,
  "fix_quality": "autonomous",
  "latitude_deg": 12.9716,
  "longitude_deg": 77.5946,
  "altitude_m": 920.0,
  "ground_speed_m_s": 1.2,
  "course_over_ground_deg": 84.0,
  "satellites_used": 9,
  "hdop": 0.8,
  "measurement_timestamp_utc": "2026-12-15T10:30:00+00:00",
  "received_at_utc": "2026-12-15T10:30:00.120+00:00",
  "age_ms": 120,
  "fresh": true
}
```

All fields shown are required keys. `latitude_deg`, `longitude_deg`,
`altitude_m`, `ground_speed_m_s`, `course_over_ground_deg`,
`measurement_timestamp_utc`, `satellites_used`, and `hdop` may have null values
when unavailable; the keys must still be present. Types are: strings for
version, status, quality and timestamps; booleans for enabled/connected/fix
valid/fresh; finite JSON numbers (never booleans) for coordinates, altitude,
speed, course and HDOP; a nonnegative integer or null for satellite count; and
a nonnegative number or null for age in milliseconds.

The only optional object key is `altitude_datum`; if `altitude_m` is non-null,
this key is required and is either `ellipsoid` or `mean_sea_level`.

`fix_status` is one of `no_fix`, `invalid`, `2d`, `3d`. `fix_quality` is one of
`unknown`, `standalone`, `differential`, `rtk_float`, `rtk_fixed`. For a valid
2D/3D fix, `fix_valid` is true; otherwise it is false. Latitude and longitude
are WGS 84 degrees in [-90, 90] and [-180, 180]. Altitude is metres above the
datum named by optional adapter metadata `altitude_datum` (`ellipsoid` or
`mean_sea_level`); use null for altitude if that datum cannot be established.
Speed is
ground speed in metres/second and must be nonnegative. Course-over-ground is
degrees clockwise from true north in [0, 360); it is null when course is not
meaningful, including at zero/near-zero speed. `satellites_used` counts
satellites used in the solution (not merely visible); HDOP is dimensionless.

`measurement_timestamp_utc` is the receiver's UTC time for the fix. It is null
when the receiver supplies no valid measurement time. `received_at_utc` is the
laptop UTC time when the adapter received the latest receiver message, even
when it reports no fix. `age_ms` is computed from that local receipt using a
monotonic clock; `fresh` is true only when connected, fix-valid, and no more
than 2,000 ms old. The freshness threshold is an adapter setting and must be
reported in deployment configuration. Device UTC and laptop UTC must not be
subtracted to compute age.

For `no_fix` or `invalid`, set `fix_valid: false`, `fresh: false`, and position,
altitude, speed and course fields to null. Keep receiver connection, quality,
satellite count and HDOP if reported. A stale last good fix may be retained
for diagnostics only; consumers must use position only when both `fix_valid`
and `fresh` are true. A disconnected adapter sets `connected: false` and
`fresh: false` immediately.

The GPS teammate can implement a standalone adapter with `start()`, `stop()`,
and `get_latest_fix()` methods. The application coordinator reads the complete
latest object (including a no-fix/disconnected state) and passes it to the
GPS-owned integration hook `runtime.publish_gps_snapshot(fix)`. That hook will
store the latest contract object under `get_system_snapshot()["gps"]`; a
FastAPI route can expose the same nested object. The hook does not exist in
this runtime today and must be added by the GPS-owning change. The adapter
must not write IMU, camera, ArUco or pose state directly. This section adds no
GPS acquisition or fabricated fix data.

## Limitations and extension points

- Android IMU reception has not been verified against physical phone traffic
  as part of this integration work.
- Camera-relative pose has not been validated against measured distances; the
  current calibration is provisional and image-size dependent.
- Accelerometer calibration is marked validated; gyroscope bias remains
  provisional; magnetometer calibration is not applied.
- The SolNet live model is binary clean/dirty and experimental. It does not
  classify damage independently.
- There is no sensor fusion, global UAV positioning, flight control or
  autonomous navigation.
- GPS is outside this runtime's scope.

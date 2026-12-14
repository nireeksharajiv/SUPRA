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

GPS is represented only as `not_configured`. Android timestamps remain
monotonic nanoseconds since phone boot. Camera arrival timestamps are laptop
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
[PyTorch install selector](https://pytorch.org/get-started/locally/). ML model
weights are expected at the path resolved by `ml.config` (typically under
`C:\SUPRA_DATASET\models\solnet_binary`). No untrained fallback is used for
the binary classifier.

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

Pose entries are camera-relative (X right, Y down, Z forward; metres), never
global UAV position. Invalid pose statuses and reprojection errors remain
available in the snapshot. Provisional poses remain explicitly unaccepted.

## Enable ML

Install compatible PyTorch, torchvision and Pillow first, then run:

```powershell
python tools/run_supra.py --enable-ml --allow-provisional
```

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
component health/errors, IMU, camera, ArUco detections, poses, ML state and an
unconfigured GPS placeholder. `IntegrationState` returns defensive copies.

Python objects are not shared between separate processes. The future FastAPI
backend can consume this interface by owning `SupraRuntime` in its application
lifespan and calling these methods from its routes. If the backend must remain
a separate process from `tools/run_supra.py`, the team must agree on an IPC
contract (for example a local service or message transport); this integration
does not invent or expose a second network API.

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
- GPS is pending the other teammate's confirmed Android packet contract. Add a
  future GPS service under `supra_core/telemetry/` and expose its snapshot via
  `IntegrationState` after that contract is agreed. Do not reuse the IMU port
  or infer a schema.

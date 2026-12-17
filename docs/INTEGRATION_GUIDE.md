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
unless `--camera-url` is supplied. Keep the IP Webcam address configured for
the current laptop in that file; the runtime does not embed a machine-specific
address.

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
python tools/run_supra.py --marker-ids 2,3 --allow-provisional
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
component health/errors, GPS, IMU, camera, ArUco detections, poses and ML state.
`IntegrationState` and `TelemetryState` return defensive copies. GPS is enabled
only when an external receiver module is supplied; an absent module is reported
as unavailable and no position is fabricated. See
[telemetry_api_contract.md](telemetry_api_contract.md) for exact methods,
schemas, the versioned adapter interface and a FastAPI lifespan example.

Python objects are not shared between separate processes. The future FastAPI
backend can consume this interface by owning `SupraRuntime` in its application
lifespan and calling these methods from its routes. If the backend must remain
a separate process from `tools/run_supra.py`, the team must agree on an IPC
contract (for example a local service or message transport); this integration
does not invent or expose a second network API.

## GPS integration status

SUPRA includes an optional serial NMEA 0183 receiver in
`supra_core.telemetry.gps_receiver` and a JSON WebSocket receiver in
`supra_core.telemetry.gps_websocket` for the Android sender. The latter listens
on port 8766 and publishes validated packets through the existing TelemetryState
callback. The serial receiver parses GP/GN GGA and RMC sentences. Existing
injected WebSocket receiver modules remain supported. GPS is disabled by
default; enable it with `--enable-gps --gps-config config/gps_config.json` and
set the actual serial port and matching baud rate in that file. The sample
configuration leaves GPS disabled and the port unset. `pyserial>=3.5,<4` is
required to access hardware (`python -m pip install "pyserial>=3.5,<4"`);
parsing tests do not need it. The runtime publishes snapshots through `get_gps_snapshot()` and
`get_system_snapshot()["gps"]`. See
[telemetry_api_contract.md](telemetry_api_contract.md) for field meanings,
freshness and limitations. No physical GPS module or fix has been validated.
For standalone runtime development (without FastAPI), Android JSON can be
received with `python tools/run_supra.py --no-imu --no-camera --gps-websocket`
or `python tools/telemetry_service.py --gps-websocket`; use ADB reverse for
port 8766 when the phone connects to `127.0.0.1`. Do not run either standalone
receiver while FastAPI owns port 8766.

For the Android app with FastAPI, start only the backend and run
`adb reverse tcp:8000 tcp:8000` and `adb reverse tcp:8766 tcp:8766` before
opening the app. USB IMU uses FastAPI's `/ws/telemetry` route on port 8000; GPS
uses the FastAPI lifespan-owned receiver on port 8766. The Android app requests
fine and coarse permissions: fine allows GPS and network providers, while
coarse-only permission uses the network provider. Cached fixes are shown only
as cached and are not transmitted as fresh measurements. The app displays
`Waiting for GPS location` until a valid live fix arrives.

When using the FastAPI backend, its lifespan starts the GPS WebSocket receiver
on port 8766 and serves `/api/gps/status` and `/api/gps/latest` on the HTTP
server. The existing IMU FastAPI WebSocket route remains `/ws/telemetry` on the
HTTP listener at port 8000. For LAN mode, bind FastAPI to `0.0.0.0`, allow
inbound TCP 8000 and 8766 through Windows Firewall on the trusted local
network, and build Android with `-PsupraBackendMode=lan`
`-PsupraBackendHost=<current-laptop-LAN-IP>`. Do not hardcode the LAN address
in source.
## Save inspections and create reports

On the dashboard, **Save inspection** stores the current camera frame. The loaded
model classifies exactly that frame, so the stored result always belongs to the
stored image. Panel ID, your own check, notes and possible damage are optional.
**Create report** in the Inspection history section writes one PDF and three CSV
files for every inspection that is not in a report yet.

| Route | Purpose |
|---|---|
| `GET /api/inspections` | Inspections, statistics and reports |
| `POST /api/inspections` | Save the current view (needs a running session and a live camera) |
| `GET /api/inspections/{id}/image` | Source image, only if its SHA-256 still matches |
| `POST /api/inspections/reports` | Create a report |
| `GET /api/inspections/reports/{id}/{file}` | Download one report file |

Everything is kept in `data/logs/inspections`, which Git ignores. Finished reports
are never changed. The sensor CSV holds the readings within 30 seconds of each
inspection and can contain exact GPS coordinates. The PDF needs Microsoft Edge or
Chrome; without one the CSV files are still created. The binary model cannot
detect damage, so its damaged count is blank and not zero.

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
- GPS receiver hardware and port/baud compatibility have not been validated.

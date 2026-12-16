# SUPRA telemetry and runtime API contract

## Lifecycle owner

`backend.main.create_app()` owns the FastAPI backend lifecycle. Its lifespan
starts the existing `TelemetryService` with only the `gps_websocket` receiver
and a shared `TelemetryState`; it does not start a second GPS receiver. The
existing FastAPI IMU route remains `/ws/telemetry`. The GPS receiver binds
`0.0.0.0:8766`; HTTP routes remain on the Uvicorn/FastAPI port. Do not also run
`tools/run_supra.py --gps-websocket` or `tools/telemetry_service.py
--gps-websocket` while the backend is running, since both would bind GPS port
8766. Run one owner for that port.

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from supra_core.integration.runtime import SupraRuntime

@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = SupraRuntime(enable_camera=True, enable_imu=True, enable_ml=False)
    app.state.supra_runtime = runtime
    await runtime.start()
    try:
        yield
    finally:
        await runtime.stop()

app = FastAPI(lifespan=lifespan)

@app.get("/api/supra/snapshot")
def snapshot(request: Request):
    return request.app.state.supra_runtime.get_system_snapshot()

@app.get("/api/supra/gps")
def gps(request: Request):
    return request.app.state.supra_runtime.get_gps_snapshot()
```

The backend application now exposes `/api/gps/status` and `/api/gps/latest`.
The examples above illustrate the separate `SupraRuntime` interface used when
the camera inspection runtime itself is embedded in an application. Runtime
and telemetry snapshots use locks and return defensive copies suitable for
JSON serialization.

The GPS endpoints return the latest state with `connection_status`, `fix_status`,
position, accuracy and speed fields, receipt time, age, `packet_fresh`, `is_fresh`, and
`is_stale`. `/api/gps/latest` places the position fields at the top level;
before a fix they are null. Previously received positions can remain visible
after disconnect or staleness, so clients must check `is_fresh` before treating
them as current. The default stale threshold is 30 seconds.

## Runtime methods

The verified public method signatures are:

```python
async def start(self) -> None
async def stop(self) -> None
def get_system_snapshot(self) -> dict[str, Any]
def get_imu_snapshot(self) -> dict[str, Any]
def get_gps_snapshot(self) -> dict[str, Any]
def get_camera_status(self) -> dict[str, Any]
def get_latest_detections(self) -> dict[str, Any]
def get_latest_pose(self) -> dict[str, Any]
def get_latest_ml_result(self) -> dict[str, Any]
```

`start()` and `stop()` are async; getters are synchronous and return defensive
copies. Startup failures are represented on component status while independent
components continue. `stop()` has bounded waits; after an unconfirmed shutdown,
the system snapshot reports `system_status: "shutdown_failed"`, and callers may
retry `stop()`.

The top-level system snapshot keys are `system_status`, `updated_at_utc`,
`health`, `components`, `imu`, `gps`, `camera`, `aruco`, `pose`, and `ml`.
`components` maps `imu`, `gps`, `camera`, `aruco`, `pose`, and `ml` to objects
with `status` and nullable `error`; optional component details are also
included. Camera status carries `connected`, `stream_state`, received and
processing FPS, frame counts and frame age/freshness. ArUco carries the latest
frame's marker list, detection flag and freshness. Pose carries marker pose
entries in camera coordinates and metres, calibration status/acceptance and
freshness. ML carries binary prediction/confidence, result timestamp/staleness,
model status/type/path and nullable error. Use pose values as live only when
`pose.live` is true; use ML values as live only when `ml.result_stale` is false.
Camera-relative pose is not global UAV position.

The IMU getter returns a stable set of fields even when the receiver is
disabled or has not received its first packet. `telemetry` contains the
existing `IMUTelemetryService` snapshot (connection/freshness metadata and its
telemetry record). `raw` contains unmodified Android sensor values, while
`calibrated` is the service telemetry record, including raw/calibrated sensor
values, sensor timestamps, accuracy, and calibration status. Nullable sensor
fields are null before the first packet:

```json
{
  "enabled": false,
  "connected": false,
  "fresh": false,
  "packet_fresh": false,
  "last_packet_age_ms": null,
  "last_connected_at_utc": null,
  "last_disconnected_at_utc": null,
  "telemetry": null,
  "raw": null,
  "calibrated": null,
  "telemetry_fresh": false,
  "telemetry_stale": true,
  "connection_status": "disconnected",
  "data_age_seconds": null,
  "device_timestamp_ns": null,
  "receiver_timestamp_utc": null
}
```

Camera getter example with acquisition disabled; these fields are from the
runtime snapshot and frame age is null until a frame arrives:

```json
{
  "enabled": false,
  "connected": false,
  "stream_state": "IDLE",
  "received_fps": 0.0,
  "processing_fps": 0.0,
  "frames_received": 0,
  "frames_processed": 0,
  "frames_skipped": 0,
  "frame_arrival_timestamp_kind": "laptop_read_completion",
  "last_frame_arrival_utc": null,
  "frame_updated_monotonic_s": null,
  "frame_age_ms": null,
  "frame_stale": true,
  "frame_live": false
}
```

Usage for the complete system snapshot and each component snapshot:

```python
system = runtime.get_system_snapshot()
camera = runtime.get_camera_status()
imu = runtime.get_imu_snapshot()
gps = runtime.get_gps_snapshot()
detections = runtime.get_latest_detections()
pose = runtime.get_latest_pose()
ml = runtime.get_latest_ml_result()
```

The system snapshot contains `system_status`, `updated_at_utc`, `health`,
`components`, `imu`, `gps`, `camera`, `aruco`, `pose`, and `ml`. A sensor that
is unavailable or disconnected remains represented with status and nullable
data. Consumers must use the freshness fields before treating retained values
as live.

## Freshness, timestamps, and errors

- IMU `packet_fresh` means the latest packet is within the configured age
  threshold (default 1 second); IMU `fresh` and `telemetry_fresh` additionally
  require an active connection. A recent packet retained across disconnect has
  `packet_fresh: true` and `fresh: false`.
- GPS `packet_fresh` means a recent fix/status packet arrived (default threshold
  30 seconds); GPS `is_fresh` additionally requires an active connection and a
  valid fix. Invalid fixes never expose coordinates as available.
- Camera `frame_live` requires an active stream and a frame within its default
  1 second threshold. ArUco `live` requires a current camera frame and recent
  detection update. Pose `live` requires a current frame with a valid pose and
  a recent valid-pose update. Camera, ArUco, and pose thresholds are configurable
  through `SupraRuntime` constructor arguments.
- ML `result_stale` becomes true when the result is older than 10 seconds or no
  result exists. Its prediction is binary Clean/Dirty; it is experimental and
  does not detect damage as a separate class.
- `updated_at_utc`, receiver timestamps, and frame/processing timestamps are UTC
  wall-clock values. Device IMU timestamps are monotonic nanoseconds since phone
  boot; they are not UTC. `frame_arrival_timestamp_kind` is
  `laptop_read_completion`, not camera capture time. All data ages/freshness
  use monotonic clocks and must not be computed by subtracting device UTC from
  laptop UTC.
- Each component entry in `components` includes `status` and nullable `error`.
  Runtime health is `degraded` when a component has an error. An incomplete
  shutdown sets `system_status` to `shutdown_failed`; do not treat it as stopped.

The runtime/state objects are in-process only. Their methods and state locks
are safe for concurrent snapshot reads, but a separate process cannot read
these Python objects. FastAPI should own the runtime in its lifespan; separate
process deployment requires a separately agreed transport.

The top-level `gps` value and `get_gps_snapshot()` have this shape. This shows
the runtime state when GPS is enabled but its receiver module is not configured;
it contains no sample coordinates:

```json
{
  "receiver_status": "unavailable",
  "connection_status": "disconnected",
  "status": "unavailable",
  "available": false,
  "fix_valid": false,
  "latest": null,
  "last_update_timestamp_utc": null,
  "data_age_seconds": null,
  "packet_fresh": false,
  "is_fresh": false,
  "is_stale": true,
  "error": "GPS receiver module is not configured"
}
```

`latest` is `null` before any packet; invalid packets are represented with null
position fields and `fix_valid: false`. GPS `status` values include `unavailable`,
`disabled`, `error`, `disconnected`, `listening`, `connecting`, `stale`,
`invalid_fix`, and `valid_fix`. `packet_fresh` means a recent message arrived;
`is_fresh` additionally requires an active connection and valid fix. The default
GPS freshness threshold is 30 seconds. IMU defaults to 1 second. Both are
monotonic receiver-side ages and configurable when constructing `SupraRuntime`.

## GPS receiver adapter contract v1

The serial receiver in `supra_core.telemetry.gps_receiver` is optional and uses
the same `GPSReceiver(log_dir)` construction and `open_log()`/`close()` lifecycle.
It uses an async `start(on_packet, on_connection)` extension for local serial
input. The built-in `supra_core.telemetry.gps_websocket` adapter accepts one
JSON GPS object per WebSocket message on port 8766. Existing injected WebSocket
adapters with `async handle(websocket, on_packet, on_connection)` remain
supported. The serial receiver parses NMEA
0183 GGA and RMC sentences, supports GP/GN talkers, and publishes only a paired
same-UTC-second fix received within a configurable 2-second monotonic window.
RMC/GGA positions differing by more than 0.00002 decimal degrees are discarded.
Serial ports,
hardware models, and readings are never assumed or fabricated.

The normalized packet fields are:

| Field | Required | Type and meaning |
| --- | --- | --- |
| `fix_status` | Yes | `fix`, `no_fix`, or `invalid` |
| `latitude` | For a fix | Finite number, WGS 84 degrees, -90..90 |
| `longitude` | For a fix | Finite number, WGS 84 degrees, -180..180 |
| `altitude_m` | No | Finite metres or null |
| `accuracy_m` | No | Finite nonnegative metres or null |
| `speed_mps` | No | Finite nonnegative ground speed in m/s or null |
| `course_over_ground_deg` or `bearing_deg` | No | Finite degrees [0,360) clockwise from true north, or null |
| `packet_sequence` | No | Nonnegative integer |
| `device_timestamp_ms` | No | Nonnegative device epoch milliseconds |
| `elapsed_realtime_ns` | No | Nonnegative device monotonic nanoseconds |
| `provider` | No | String; defaults to `unknown` |
| `is_mock` | No | Boolean or null |
| `fix_quality` | No | Integer 0..8, NMEA GGA quality vocabulary |
| `satellites` | No | Integer 0..99 |
| `hdop` | No | Finite, nonnegative horizontal dilution of precision |
| `measurement_timestamp_utc` | No | ISO 8601 UTC time of measurement |

`fix_valid` may also be supplied as a boolean, but coordinates are considered
valid only when `fix_status` is `fix` and both coordinates pass validation.
For `no_fix` or `invalid`, the state clears the exposed position and sets
`available` and `is_fresh` false. The receiver calls `on_connection` as its
connection changes; the runtime handler also tracks the WebSocket lifecycle.
The local receipt timestamp is assigned when `on_packet` runs. Device time is
preserved separately and is never used to calculate freshness.

This adapter packet is the current Python runtime contract named
`supra.gps.fix.v1`. Satellite count, HDOP and NMEA fix quality are preserved
when supplied by the serial adapter. NMEA quality values are 0 invalid, 1 GPS,
2 DGPS, 3 PPS, 4 RTK fixed, 5 RTK float, 6 estimated/dead reckoning, 7 manual,
and 8 simulation. Quality 0 and RMC status V publish `no_fix`; these clear the
exposed valid position. The receiver does not represent a no-fix reading as a
valid coordinate.
Invalid input records an error and never exposes its coordinates as a valid
position. The last received state remains available for diagnosis; consumers
must require `is_fresh` before acting on a fix.

### Built-in serial receiver

`config/gps_config.json` controls the local adapter. Defaults are disabled,
port unset, 9600 baud, 1 second read timeout, 2 second reconnect and pairing
intervals, and CSV logging enabled. Set `enabled` to true and `port` to the actual device port
(for example, the OS-reported COM port on Windows or `/dev/ttyUSB0` on Linux).
The baud rate must match the receiver configuration. `pyserial` 3.x (tested
against the 3.5 API baseline) is an optional runtime dependency
(`python -m pip install "pyserial>=3.5,<4"`); it is not installed by
SUPRA. The NMEA parser has no serial dependency.

Run the Android JSON receiver with `python tools/run_supra.py --no-camera --gps-websocket`
or `python tools/telemetry_service.py --no-imu --gps-websocket`. Run serial mode with
`python tools/run_supra.py --enable-gps --gps-config config/gps_config.json` or
`python tools/telemetry_service.py --gps-serial --gps-config config/gps_config.json`.
Use Device Manager → Ports (COM & LPT) on Windows, or `ls /dev/ttyUSB* /dev/ttyACM*`
on Linux to identify the OS-assigned port. Configure logging and the receiver
port separately from `stream_config.json`. On serial disconnect the receiver
closes the port, reports the connection as disconnected, and retries at the
configured interval; malformed/checksum-invalid lines are discarded. A fix
requires a matching-time GGA and RMC pair. Shutdown signals the reader and
verifies its thread exits within its read-timeout bound plus two seconds.

No physical GPS module, serial link, antenna, or hardware fix was available for
validation. GPS quality behavior and port/baud compatibility therefore still
require hardware verification.

## IMU snapshot

The Android sender still connects to `ws://127.0.0.1:8765` when using
`adb reverse tcp:8765 tcp:8765`. The original packet keys, per-sensor values,
device monotonic nanosecond timestamps, sequence validation, calibrated
processing, and existing CSV columns remain owned by
`tools.imu_receiver` and `IMUTelemetryService`. The runtime adds `raw`,
`calibrated`, `connection_status`, `telemetry_fresh`, `telemetry_stale`,
`device_timestamp_ns`, and `receiver_timestamp_utc`; it does not rename the
Android packet schema. Runtime IMU freshness requires both an active client
and a packet within the configured threshold.

## Standalone telemetry service

`tools/telemetry_service.py` is a telemetry-only launcher over the same
`SupraRuntime` lifecycle. If it is used as a separate process, a FastAPI process
cannot read its Python objects. In-process FastAPI ownership is recommended;
separate-process deployments need an agreed IPC or HTTP transport implemented
by the backend team. There is currently no FastAPI server in SUPRA.

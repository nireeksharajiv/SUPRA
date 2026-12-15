# SUPRA telemetry API contract

`supra_core.telemetry.TelemetryState` is the read interface for the future API.
Run it in the same Python process as `TelemetryService`: the service owns the
existing IMU and GPS WebSocket handlers and their shared in-memory state.
Standalone receiver processes do not share that state; use the integrated
service command when starting the backend.

## Python interface

- `state.get_latest_gps()` / `state.get_latest_imu()` return the latest reading
  or `None` before the first valid packet.
- `state.get_gps_status()` / `state.get_imu_status()` return connection state,
  availability, the latest reading, receiver update time, data age, and fresh /
  stale flags.
- `state.get_combined()` returns both status objects and a generation timestamp.
- Connection status is `connected` when one or more WebSocket clients are
  connected and `disconnected` otherwise.
- `available` means a valid reading has been received. `is_stale` is true when
  there is no reading or its age exceeds the configured threshold.
- Freshness uses a monotonic clock. The reading also carries UTC receiver time
  and the device timestamp supplied in the packet.
- Default stale thresholds are 30 seconds for GPS and 1 second for IMU; both
  are configurable on `TelemetryState` and the service CLI.

## Example combined response

```json
{
  "generated_at_utc": "2026-12-15T06:40:00+00:00",
  "gps": {
    "connection_status": "connected",
    "available": true,
    "latest": {
      "latitude": 12.9716,
      "longitude": 77.5946,
      "altitude_m": 920.0,
      "accuracy_m": 5.0,
      "speed_mps": null,
      "bearing_deg": null,
      "provider": "network",
      "device_timestamp_ms": 1797331200000,
      "elapsed_realtime_ns": 768801168429443,
      "receiver_timestamp_utc": "2026-12-15T06:39:59.950000+00:00",
      "sequence_number": 482,
      "fix_status": "fix",
      "is_mock": false
    },
    "last_update_timestamp_utc": "2026-12-15T06:39:59.950000+00:00",
    "data_age_seconds": 0.05,
    "is_fresh": true,
    "is_stale": false
  },
  "imu": {
    "connection_status": "connected",
    "available": true,
    "latest": {
      "accelerometer": {"timestamp_ns": 900100, "values": [0.1, 0.2, 9.7], "accuracy": 3},
      "gyroscope": {"timestamp_ns": 900110, "values": [0.01, 0.02, 0.03], "accuracy": 3},
      "magnetometer": {"timestamp_ns": 900120, "values": [30.0, -40.0, -90.0], "accuracy": 3},
      "magnetometer_bias": [1.0, -2.0, 0.5],
      "device_timestamp_ns": 900120,
      "receiver_timestamp_utc": "2026-12-15T06:39:59.980000+00:00",
      "sequence_number": 1904
    },
    "last_update_timestamp_utc": "2026-12-15T06:39:59.980000+00:00",
    "data_age_seconds": 0.02,
    "is_fresh": true,
    "is_stale": false
  }
}
```

## FastAPI integration

Create one `TelemetryService` during FastAPI lifespan, call `await service.start()`,
store `service.state` on `app.state`, and call `await service.close()` at shutdown.
The GET handlers can serialize `get_combined()`, `get_gps_status()`, and
`get_imu_status()` directly. Do not start the standalone receivers on the same
ports while this service is running.

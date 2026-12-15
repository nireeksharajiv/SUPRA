# Physical serial GPS

The main `SupraRuntime` can optionally read a physical GPS receiver that emits
NMEA 0183 over a serial/USB port. The flow is serial input → NMEA parser →
coordinate/fix validation → `IntegrationState` → runtime GPS/system snapshots.
GPS is disabled by default, and the serial component is independent of camera,
IMU, ML, ArUco, and flight-control behavior.

## Configure and start

Identify the receiver's Windows port in Device Manager under **Ports (COM &
LPT)**, or inspect available serial devices in PowerShell. Connect the module
and confirm its baud rate from its documentation/configuration; neither a COM
port nor a baud rate is assumed by SUPRA. Supply both explicitly:

```powershell
python tools/run_supra.py --enable-gps --gps-serial-port COM4 --gps-baud-rate 9600
```

`COM4` and `9600` above are examples only. Optional tuning flags are
`--gps-read-timeout` (default 1 second) and `--gps-reconnect-interval` (default
3 seconds). The service uses a finite serial read timeout, retries after
unavailable hardware or disconnection, and closes/cancels reads during runtime
shutdown. GPS remains disconnected/waiting if hardware is absent; other runtime
components continue.

Install project dependencies with `pip install -r requirements.txt`; this adds
`pyserial`. The parser itself has no hardware requirement.

## NMEA handling and fix status

The parser accepts checksummed GP and GN GGA/RMC sentences. It validates
checksums, UTC fields, coordinate ranges and finite measurements; converts
degrees/minutes and N/S/E/W to decimal degrees; and converts RMC speed from
knots to metres per second. GGA contributes fix quality, satellites, HDOP,
altitude and time. RMC contributes validity, speed, course and UTC date/time.
GGA quality zero and RMC status `V` produce `no_fix`; malformed or invalid
sentences are ignored with debug diagnostics and do not create a valid fix.

`runtime.get_gps_snapshot()` and `runtime.get_system_snapshot()["gps"]` expose
enabled/connected/available, `fix_status`, `fix_valid`, `fresh`, `stale`, age,
last receiver update time, normalized telemetry and the most recent connection
error. Freshness uses a 2 second monotonic age threshold and requires a connected
serial receiver. Coordinates are null for no-fix readings.

## Android GPS coexistence

Android GPS remains the existing WebSocket receiver on port 8766, owned by the
standalone `TelemetryService`, with its existing JSON schema and `TelemetryState`
unchanged. It is not routed into the main runtime's `IntegrationState`; there is
no implicit source priority or overwrite policy. Use one source's owning process
for a given consumer. The standalone service and main runtime both use IMU port
8765, so do not start both listeners simultaneously on the same host.

## Tests and hardware status

Run parser, mocked serial, and runtime tests with:

```powershell
python -m pytest tests/test_nmea.py tests/test_serial_gps_service.py
```

These tests use generated checksummed NMEA sentences and mocked serial devices.
They do not verify a physical module, its COM-port permissions, antenna/fix
quality, wiring, or actual baud rate. Hardware validation requires connecting
the intended GPS module and confirming incoming NMEA data and live snapshots.

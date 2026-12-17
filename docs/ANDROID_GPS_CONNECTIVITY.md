# SUPRA Android GPS and network setup

The Android sender uses the existing FastAPI WebSocket services. In USB mode,
FastAPI owns TCP 8000 (including `/ws/telemetry` for IMU) and the GPS receiver
owns TCP 8766. LAN mode uses the same ports on the backend computer's reachable
IP. The app's backend address is supplied at build time; no laptop address is
embedded in source. Do not start a standalone telemetry runtime alongside
FastAPI, because both may try to own the GPS listener on port 8766.

## USB development

From the backend repository root, activate its existing Python environment
and start the FastAPI application (which owns the GPS WebSocket through its
lifespan):

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another PowerShell window, establish the ADB reverse tunnels:

```powershell
adb -s RZCX40Y7RHN reverse tcp:8000 tcp:8000
adb -s RZCX40Y7RHN reverse tcp:8766 tcp:8766
```

Build and install the USB configuration from the Android project:

```powershell
Set-Location 'C:\Users\HP-VICTUS\StudioProjects\SUPRA_IMU'
.\gradlew.bat testDebugUnitTest assembleDebug
adb install -r .\app\build\outputs\apk\debug\app-debug.apk
```

The default host is `127.0.0.1`; USB IMU uses FastAPI's
`/ws/telemetry` endpoint on port 8000 and GPS uses port 8766. Port 8765 is not
used by this Android-to-FastAPI configuration.

## Wi-Fi deployment

Connect the phone and backend computer to a network where they can reach each
other. Find the computer's current LAN address, then start the API and its GPS
WebSocket listener. For example, from the repository root in the activated
Python environment:

```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

The GPS WebSocket listener is owned by FastAPI and binds to `0.0.0.0:8766`.
The FastAPI IMU WebSocket route is `/ws/telemetry` on its HTTP listener (TCP
8000). Permit inbound TCP 8000 and 8766 through the computer's firewall,
restricted to the trusted local network. If the private-network firewall blocks
these ports, run this command in elevated PowerShell:

```powershell
New-NetFirewallRule -DisplayName 'SUPRA telemetry (private LAN)' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8000,8766 -Profile Private -RemoteAddress LocalSubnet
```

Port 8765 is only needed if you also run a separate legacy IMU listener. Set
the backend computer's current LAN address in this variable:

```powershell
$backendLanAddress = '192.168.1.25' # Replace with the computer's current LAN address
```

The phone must be able to open `http://${backendLanAddress}:8000` and
`ws://${backendLanAddress}:8766`.

## Cloud WebSocket endpoints

When the backend is deployed with `SUPRA_GPS_INGRESS=websocket`, GPS JSON
messages use the FastAPI listener at `/ws/gps`; IMU continues to use
`/ws/telemetry`. The Android sender should connect to
`wss://<render-host>/ws/gps` and `wss://<render-host>/ws/telemetry` respectively.
This keeps both protocols on Render's single public web-service port. Configure
the Render service's `SUPRA_CORS_ORIGINS` for browser origins; it does not
authenticate Android clients.

Build the Android app with the backend computer's current LAN address:

```powershell
Set-Location 'C:\Users\HP-VICTUS\StudioProjects\SUPRA_IMU'
.\gradlew.bat testDebugUnitTest assembleDebug `
  -PsupraBackendMode=lan `
  -PsupraBackendHost="$backendLanAddress"
adb install -r .\app\build\outputs\apk\debug\app-debug.apk
```

Set `$backendLanAddress` to the address shown by the computer's network
configuration. Do not include `http://`, `ws://`, or a port. The app uses
`ws://<host>:8000/ws/telemetry` for IMU and `ws://<host>:8766` for GPS. A
changed DHCP address requires rebuilding the app with the new address.

## GPS callback interval and verification

The Android location request defaults to 5 seconds. On the connected
SM_A356E device, accepted network-provider callbacks were observed about every
20 seconds with 100 m reported accuracy; Android treats the requested interval
as a hint and provider scheduling can be slower. Configure a different request
interval in milliseconds when building, for example:

```powershell
.\gradlew.bat testDebugUnitTest assembleDebug -PsupraGpsIntervalMs=10000
```

The request interval is a hint to Android's GPS provider, not a guaranteed
packet rate. Signal conditions, provider scheduling, device power policy and
foreground lifecycle can produce longer gaps. The sender logs callback gaps
under the `SUPRA_IMU` tag. The activity registers location updates while it is
resumed and removes them when paused; keep it open in the foreground for this
verification. It does not request background location or run a location
foreground service.

Check the backend with:

```powershell
Invoke-RestMethod "http://${backendLanAddress}:8000/api/gps/status"
Invoke-RestMethod "http://${backendLanAddress}:8000/api/gps/latest"
adb logcat -s SUPRA_IMU
```

Look for GPS callback interval logs and a connected receiver with a recent
valid fix. A stale last fix is not retransmitted after it exceeds 30 seconds.
USB ADB reverse remains the recommended development route; wireless operation
requires a real shared-network test and is not verified by a build alone.

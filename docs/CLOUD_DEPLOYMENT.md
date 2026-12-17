# SUPRA cloud deployment preparation

This repository is prepared for a Vercel static frontend and a Render FastAPI
web service. These files configure builds and runtime behavior; they do not
create either service or provision a paid persistent disk.

## Architecture

```mermaid
flowchart LR
  Browser["Operator browser"] -->|HTTPS| Vercel["Vercel: React + Vite"]
  Browser -->|HTTPS API, MJPEG, WSS| Render["Render: FastAPI"]
  Phone["Android IMU and GPS"] -->|WSS| Render
  Edge["Camera on field LAN"] -->|reachable stream URL| Render
  Render --> Pipeline["ArUco, pose and optional ML"]
  Render --> Disk["Render persistent disk<br/>inspections, images, logs, reports"]
```

The camera must be reachable from Render. A camera on a private field LAN
cannot be reached directly by the cloud service; use a secure edge relay or
another authenticated, reachable stream endpoint. Do not expose an IP Webcam
or camera directly to the public internet.

## Render configuration

The repository-root `render.yaml` defines the Docker web service and the
repository-root `Dockerfile` supplies a Linux Python runtime plus Chromium.
It binds Uvicorn to `0.0.0.0` and Render's `PORT`. The GPS
receiver can use `/ws/gps` on that same public listener by setting
`SUPRA_GPS_INGRESS=websocket`; this avoids depending on a second public port.
Local development keeps the existing separate GPS listener by default.

Before deploying:

1. Connect the repository to Render and review the Blueprint settings. Do not
   deploy until you have selected an appropriate service plan.
2. Attach a persistent disk to the web service at `/var/data`. The blueprint
   points `SUPRA_RUNTIME_DIR` and `SUPRA_DATA_ROOT` there, but deliberately
   does not provision a disk. Without the disk, inspection images, history,
   reports and sensor logs can be lost when the service restarts or redeploys.
3. Configure the Blueprint's unsynced values:
   - `SUPRA_CORS_ORIGINS`: comma-separated exact Vercel production and required
     preview origins, for example `https://your-app.vercel.app`. Do not use
     `*`.
   - `SUPRA_STREAM_URL`: the camera/edge service's reachable HTTP(S) MJPEG URL.
   - `SUPRA_STREAM_USERNAME` and `SUPRA_STREAM_PASSWORD`: optional stream
     authentication; keep these in Render's environment settings.
4. Copy any approved camera calibration file(s) to
   `/var/data/calibration/results/<run-id>/camera_intrinsics.json`. Existing
   calibration outputs are ignored by Git and are not deployed automatically.
5. Provision only the exact approved model checkpoint(s) outside Git. Set
   `SUPRA_MODEL_PATH` for the three-class model and/or
   `SUPRA_SOLNET_BINARY_MODEL_PATH` for the binary model to the mounted path.
   For example, the default binary path under `SUPRA_DATA_ROOT` is
   `/var/data/ml/models/solnet_binary/e2a_lighting_colour_groupkfold/fold_05/solnet_binary_fold_05_best.pth`.
   No checkpoint is bundled by this repository configuration.
6. To generate PDFs, provide a compatible headless Chromium/Chrome executable
   in the runtime image and optionally set `SUPRA_PDF_BROWSER` to its path.
   CSV generation does not require a browser. PDF generation reports an
   explicit error when no browser can produce a PDF.

The Render service exposes the existing `/ws/telemetry` IMU endpoint and the
new `/ws/gps` endpoint over the same HTTPS-origin WebSocket connection. Browser
WebSocket origins are checked against `SUPRA_CORS_ORIGINS`. This origin check
is not authentication: the backend currently has no user authentication or
authorization. Do not expose operational controls, GPS, or inspection records
to untrusted users before adding an access-control layer.

## Vercel configuration

Create a Vercel project connected to this repository and set its Root Directory
to `frontend`. `frontend/vercel.json` configures the Vite build, `dist` output,
and SPA route fallback.

Set this build environment variable for Production and any Preview deployment
that should talk to the cloud backend:

- `VITE_API_BASE_URL`: the Render service origin, e.g.
  `https://your-supra-api.onrender.com` (no trailing slash required).

Add each browser origin that will use the backend to Render's
`SUPRA_CORS_ORIGINS`. Vite embeds `VITE_API_BASE_URL` at build time; changing it
requires a new frontend deployment. When it is unset, local development
continues to use same-origin relative URLs and the existing Vite proxies.

## Environment variables

| Variable | Purpose | Local default / deployment note |
| --- | --- | --- |
| `PORT` | Render's public HTTP/WebSocket listener port | Read by the Render start command |
| `SUPRA_RUNTIME_DIR` | Persistent runtime root for logs, inspections and reports | Defaults to repository `data`; Render config uses `/var/data` |
| `SUPRA_DATA_ROOT` | ML dataset/model path root | Defaults to `C:\SUPRA_DATASET`; Render config uses `/var/data/ml` |
| `SUPRA_MODEL_PATH` | Exact three-class model checkpoint path | Optional; must point to a provisioned checkpoint |
| `SUPRA_SOLNET_BINARY_MODEL_PATH` | Exact binary SolNet checkpoint path | Optional; must point to a provisioned checkpoint |
| `SUPRA_STREAM_URL` | Reachable camera or edge MJPEG URL | If unset, existing `config/stream_config.json` is used |
| `SUPRA_STREAM_USERNAME` / `SUPRA_STREAM_PASSWORD` | Camera stream credentials | Optional; store only in service environment settings |
| `SUPRA_STREAM_CONFIG` | Alternate stream JSON file path | Defaults to repository `config/stream_config.json` |
| `SUPRA_CALIBRATION_RESULTS_DIR` | Calibration results directory | Defaults to `<SUPRA_RUNTIME_DIR>/calibration/results` |
| `SUPRA_CORS_ORIGINS` | Comma-separated exact browser origins | Empty locally; must be set for cross-origin production browser access |
| `SUPRA_GPS_INGRESS` | `listener` for existing separate listener, or `websocket` for `/ws/gps` | Defaults to `listener`; Render config sets `websocket` |
| `SUPRA_GPS_HOST` / `SUPRA_GPS_PORT` | Bind address and port for listener-mode GPS | Defaults to `0.0.0.0:8766`; ignored in websocket-ingress mode |
| `SUPRA_GPS_CONFIG` | Serial GPS receiver configuration file | Optional local hardware input; serial GPS is not configured for Render |
| `SUPRA_PDF_BROWSER` | Headless browser executable used for PDF output | Optional; executable must exist in the runtime |
| `VITE_API_BASE_URL` | Backend origin compiled into the Vite frontend | Unset locally; set in Vercel build environment |

`SUPRA_STREAM_URL` takes precedence over `SUPRA_STREAM_CONFIG` and the checked-in
local configuration. Do not commit credentials, model files, private calibration
data, or populated environment files.

## Hardware and cloud limitations

- The backend fetches a network MJPEG URL; it cannot open the browser's camera
  or a laptop-attached camera from Render.
- For a field camera behind NAT/private LAN, run an edge relay on that network
  and securely deliver its stream to the backend. The relay is not part of this
  repository.
- An Android sender must be configured to connect by `wss://<render-host>/ws/telemetry`
  for IMU and `wss://<render-host>/ws/gps` for GPS. The Android project is
  separate from this repository and its cloud URL/configuration has not been
  changed.
- A physical serial GPS/IMU attached to a laptop is not available to Render.
  It requires an edge service that forwards telemetry over an authenticated
  outbound connection.
- Calibration results and trained checkpoints are not included in the deployed
  source. Missing model files disable ML initialization; no replacement weights
  or altered preprocessing are used.
- Render filesystem persistence requires the operator to attach and maintain a
  disk. A disk-backed service is single-instance; evaluate scaling and backup
  requirements before relying on local file storage.

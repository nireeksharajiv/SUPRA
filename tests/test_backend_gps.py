"""FastAPI integration tests for the shared GPS WebSocket telemetry state."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

from fastapi.testclient import TestClient
# GPS runs on its own TCP listener, separate from the in-process FastAPI ASGI app.
from websockets.sync.client import connect as connect_websocket

from backend.main import create_app


def gps_fix(**overrides):
    packet = {
        "fix_status": "fix",
        "latitude": 12.345,
        "longitude": 67.89,
        "altitude_m": 123.4,
        "accuracy_m": 4.5,
        "speed_mps": 2.0,
        "course_over_ground_deg": 90.0,
        "device_timestamp_ms": 1797331200000,
        "measurement_timestamp_utc": "2026-12-15T12:00:00+00:00",
    }
    packet.update(overrides)
    return packet


class TestBackendGps(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.app = create_app(repo_root=Path(self._tmp.name), gps_host="127.0.0.1", gps_port=0)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _gps_url(self) -> str:
        port = self.app.state.gps_telemetry_service.bound_ports["gps"]
        return f"ws://127.0.0.1:{port}"

    def test_initial_waiting_state_and_latest_shape(self) -> None:
        with TestClient(self.app) as client:
            status = client.get("/api/gps/status")
            latest = client.get("/api/gps/latest")

        self.assertEqual(status.status_code, 200)
        body = status.json()
        self.assertEqual(body["connection_status"], "disconnected")
        self.assertIsNone(body["latest"])
        self.assertFalse(body["is_fresh"])
        self.assertEqual(latest.status_code, 200)
        latest_body = latest.json()
        self.assertFalse(latest_body["available"])
        self.assertIsNone(latest_body["latitude"])
        self.assertIsNone(latest_body["longitude"])
        self.assertIsNone(latest_body["speed_mps"])
        self.assertFalse(latest_body["is_fresh"])

    def test_phone_connection_valid_fix_and_disconnect(self) -> None:
        with TestClient(self.app) as client:
            with connect_websocket(self._gps_url()) as websocket:
                websocket.send(json.dumps(gps_fix()))
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    latest = client.get("/api/gps/latest").json()
                    if latest["available"]:
                        break
                    time.sleep(0.01)

                self.assertTrue(latest["available"])
                self.assertEqual(latest["latitude"], 12.345)
                self.assertEqual(latest["longitude"], 67.89)
                self.assertEqual(latest["altitude_m"], 123.4)
                self.assertEqual(latest["accuracy_m"], 4.5)
                self.assertEqual(latest["speed_mps"], 2.0)
                self.assertEqual(latest["fix_status"], "fix")
                self.assertEqual(latest["connection_status"], "connected")
                self.assertTrue(latest["is_fresh"])

            disconnected = client.get("/api/gps/status").json()
            self.assertEqual(disconnected["connection_status"], "disconnected")
            self.assertTrue(disconnected["latest"]["fix_valid"])
            self.assertFalse(disconnected["is_fresh"])

    def test_invalid_fix_never_exposes_coordinates_as_available(self) -> None:
        with TestClient(self.app) as client:
            with connect_websocket(self._gps_url()) as websocket:
                websocket.send(json.dumps(gps_fix(latitude=95.0)))
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    latest = client.get("/api/gps/latest").json()
                    if latest["fix_status"] == "invalid":
                        break
                    time.sleep(0.01)

                self.assertEqual(latest["fix_status"], "invalid")
                self.assertFalse(latest["available"])
                self.assertIsNone(latest["latitude"])
                self.assertIsNone(latest["longitude"])
                self.assertFalse(latest["is_fresh"])
                self.assertIsNotNone(latest["error"])

    def test_connected_fix_becomes_stale(self) -> None:
        stale_app = create_app(
            repo_root=Path(self._tmp.name) / "stale",
            gps_host="127.0.0.1",
            gps_port=0,
            gps_stale_after_seconds=0.05,
        )
        with TestClient(stale_app) as client:
            with connect_websocket(
                f"ws://127.0.0.1:{stale_app.state.gps_telemetry_service.bound_ports['gps']}"
            ) as websocket:
                websocket.send(json.dumps(gps_fix()))
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    status = client.get("/api/gps/status").json()
                    if status["is_fresh"]:
                        break
                    time.sleep(0.01)
                time.sleep(0.08)
                status = client.get("/api/gps/status").json()
                self.assertEqual(status["connection_status"], "connected")
                self.assertEqual(status["status"], "stale")
                self.assertFalse(status["is_fresh"])
                self.assertEqual(status["latest"]["latitude"], 12.345)

    def test_fastapi_websocket_ingress_uses_shared_public_port(self) -> None:
        runtime_dir = Path(self._tmp.name) / "persistent"
        app = create_app(
            repo_root=Path(self._tmp.name) / "websocket",
            runtime_data_dir=runtime_dir,
            gps_ingress="websocket",
            cors_origins=("https://supra.example",),
        )
        with TestClient(app) as client:
            preflight = client.options(
                "/api/gps/latest",
                headers={
                    "Origin": "https://supra.example",
                    "Access-Control-Request-Method": "GET",
                },
            )
            self.assertEqual(preflight.status_code, 200)
            self.assertEqual(
                preflight.headers["access-control-allow-origin"], "https://supra.example"
            )
            self.assertIsNone(app.state.gps_telemetry_service.bound_ports["gps"])

            with client.websocket_connect(
                "/ws/gps", headers={"origin": "https://supra.example"}
            ) as websocket:
                websocket.send_json(gps_fix())
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    latest = client.get("/api/gps/latest").json()
                    if latest["available"]:
                        break
                    time.sleep(0.01)
                self.assertTrue(latest["available"])
                self.assertEqual(latest["latitude"], 12.345)

            self.assertEqual(
                client.get("/api/gps/status").json()["connection_status"], "disconnected"
            )

        gps_logs = list((runtime_dir / "logs" / "gps").glob("gps_ws_*.csv"))
        self.assertEqual(len(gps_logs), 1)
        self.assertIn("12.345", gps_logs[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

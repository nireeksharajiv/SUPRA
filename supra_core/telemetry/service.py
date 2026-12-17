"""Run the existing IMU and GPS receivers with one shared telemetry state."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, is_dataclass
import logging
from pathlib import Path
from typing import Any

from websockets.asyncio.server import serve

from .state import TelemetryState

logger = logging.getLogger("supra.telemetry")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TelemetryService:
    """Own both existing WebSocket handlers and expose their shared state.

    The receiver modules are injected to keep their validation and CSV behavior
    as the single source of truth. This service must run in the same process as
    any FastAPI application that reads ``state``.
    """

    def __init__(
        self,
        *,
        imu_receiver: Any | None = None,
        gps_receiver_module: Any | None = None,
        imu_host: str = "0.0.0.0",
        imu_port: int = 8765,
        gps_host: str = "0.0.0.0",
        gps_port: int = 8766,
        imu_log_dir: Path | None = None,
        gps_log_dir: Path | None = None,
        state: TelemetryState | None = None,
    ) -> None:
        self.imu_receiver = imu_receiver
        self.gps_receiver_module = gps_receiver_module
        self.imu_host, self.imu_port = imu_host, imu_port
        self.gps_host, self.gps_port = gps_host, gps_port
        self.imu_log_dir = Path(imu_log_dir) if imu_log_dir else PROJECT_ROOT / "data" / "logs" / "imu"
        self.gps_log_dir = Path(gps_log_dir) if gps_log_dir else PROJECT_ROOT / "data" / "logs" / "gps"
        self.state = state or TelemetryState()
        self._imu_server = None
        self._gps_server = None
        self._imu_csv_file = None
        self._gps_receiver = None
        self._gps_display_task: asyncio.Task | None = None
        self._close_lock = asyncio.Lock()
        self._started = False
        self._gps_external_ingress = False

    @property
    def bound_ports(self) -> dict[str, int | None]:
        return {
            "imu": self._bound_port(self._imu_server),
            "gps": self._bound_port(self._gps_server),
        }

    @staticmethod
    def _bound_port(server: Any) -> int | None:
        if server is None or not server.sockets:
            return None
        return int(server.sockets[0].getsockname()[1])

    @property
    def accepts_external_gps(self) -> bool:
        return self._gps_external_ingress

    async def start(self, *, gps_external_ingress: bool = False) -> None:
        if self._started or self._imu_server is not None or self._gps_server is not None:
            raise RuntimeError("telemetry service is already started")
        if self.imu_receiver is None and self.gps_receiver_module is None:
            raise RuntimeError("no telemetry receiver is configured")
        if self.imu_receiver is not None:
            self.state.set_receiver_status("imu", "starting")
        else:
            self.state.set_receiver_status("imu", "unavailable")
        if self.gps_receiver_module is not None:
            self.state.set_receiver_status("gps", "starting")
        else:
            self.state.set_receiver_status("gps", "unavailable")
        self._gps_external_ingress = gps_external_ingress
        try:
            if self.imu_receiver is not None:
                self._imu_csv_file, imu_writer = self.imu_receiver.create_csv_logger(self.imu_log_dir)
                self._imu_server = await serve(
                    lambda websocket: self.imu_receiver.handle_client(
                        websocket, self._imu_csv_file, imu_writer,
                        on_packet=self.state.update_imu,
                        on_connection=lambda connected: self.state.set_connection("imu", connected),
                        on_connect=lambda: self.state.can_accept_connection("imu"),
                    ),
                    self.imu_host, self.imu_port, max_size=64 * 1024,
                    ping_interval=20, ping_timeout=20,
                )
                self.state.set_receiver_status("imu", "listening")
            if self.gps_receiver_module is not None:
                self._gps_receiver = self.gps_receiver_module.GPSReceiver(self.gps_log_dir)
                self._gps_receiver.open_log()
                if gps_external_ingress:
                    if not callable(getattr(self._gps_receiver, "parse_message", None)):
                        raise RuntimeError("configured GPS receiver does not support external ingress")
                elif callable(getattr(self._gps_receiver, "start", None)):
                    await self._gps_receiver.start(
                        on_packet=lambda packet: self.state.update_gps(packet),
                        on_connection=lambda connected: self.state.set_connection("gps", connected),
                    )
                else:
                    self._gps_server = await serve(
                        self._handle_gps_client,
                        self.gps_host, self.gps_port, ping_interval=20, ping_timeout=20,
                    )
                self.state.set_receiver_status("gps", "listening")
                self._gps_display_task = asyncio.create_task(
                    self._display_gps_freshness(), name="supra-gps-display"
                )
            self._started = True
        except BaseException as exc:
            try:
                await self.close()
            except Exception:
                logger.exception("Telemetry startup rollback had cleanup failures")
            message = f"{type(exc).__name__}: {exc}"
            for name, configured in (("imu", self.imu_receiver), ("gps", self.gps_receiver_module)):
                if configured is not None:
                    self.state.set_receiver_status(name, "error", message)
            raise

    def handle_gps_payload(self, message: str | bytes) -> None:
        """Validate, persist, and publish one GPS message from the FastAPI WebSocket."""
        receiver = self._gps_receiver
        if not self._gps_external_ingress or receiver is None:
            raise RuntimeError("external GPS WebSocket ingress is not enabled")
        packet = receiver.parse_message(message)
        if packet is None:
            return
        self.state.update_gps(packet)
        receiver.record_packet(packet)

    async def _handle_gps_client(self, websocket) -> None:
        if not self.state.can_accept_connection("gps"):
            logger.warning("Rejecting concurrent GPS client: %s", websocket.remote_address)
            await websocket.close(code=1013, reason="GPS receiver already has a client")
            return
        self.state.set_connection("gps", True)
        logger.info("GPS WebSocket client connected: %s", websocket.remote_address)

        def publish_fix(fix: Any) -> None:
            packet = asdict(fix) if is_dataclass(fix) else fix
            if self.state.update_gps(packet):
                latest = self.state.get_latest_gps()
                accuracy = latest.get("accuracy_m")
                accuracy_text = f"{accuracy:.1f} m" if accuracy is not None else "unavailable"
                logger.info(
                    "GPS location: latitude=%.7f longitude=%.7f accuracy=%s",
                    latest["latitude"], latest["longitude"], accuracy_text,
                )
            else:
                if isinstance(packet, dict) and packet.get("fix_status") == "no_fix":
                    logger.info("GPS: Waiting for GPS location")
                else:
                    logger.warning("GPS receiver produced an invalid update")

        try:
            await self._gps_receiver.handle(
                websocket,
                on_packet=publish_fix,
                on_connection=lambda _connected: None,
            )
        finally:
            self.state.set_connection("gps", False)
            logger.info("GPS WebSocket client disconnected")

    async def _display_gps_freshness(self) -> None:
        was_waiting: bool | None = None
        interval = min(1.0, self.state.gps_stale_after_seconds)
        while True:
            snapshot = self.state.get_gps_status()
            waiting = not snapshot["is_fresh"]
            if waiting and was_waiting is not True:
                logger.info(
                    "GPS: Waiting for GPS location (status=%s, connection=%s)",
                    snapshot["status"], snapshot["connection_status"],
                )
            was_waiting = waiting
            await asyncio.sleep(interval)

    async def close(self) -> None:
        async with self._close_lock:
            errors: dict[str, list[str]] = {"gps": [], "imu": []}
            display_task = self._gps_display_task
            if display_task is not None:
                display_task.cancel()
                try:
                    await display_task
                except asyncio.CancelledError:
                    pass
                self._gps_display_task = None
            servers = (("gps", self._gps_server), ("imu", self._imu_server))
            for name, server in servers:
                if server is not None:
                    try:
                        server.close()
                    except Exception as exc:
                        errors[name].append(f"server close: {type(exc).__name__}: {exc}")
            for name, server in servers:
                if server is not None:
                    try:
                        await server.wait_closed()
                    except Exception as exc:
                        errors[name].append(f"server wait: {type(exc).__name__}: {exc}")
                    else:
                        if name == "gps":
                            self._gps_server = None
                        else:
                            self._imu_server = None
            receiver = self._gps_receiver
            if receiver is not None:
                try:
                    if callable(getattr(receiver, "start", None)):
                        await asyncio.to_thread(receiver.close)
                    else:
                        receiver.close()
                    self._gps_receiver = None
                except Exception as exc:
                    errors["gps"].append(f"receiver close: {type(exc).__name__}: {exc}")
            csv_file = self._imu_csv_file
            if csv_file is not None:
                try:
                    csv_file.flush()
                except Exception as exc:
                    errors["imu"].append(f"CSV flush: {type(exc).__name__}: {exc}")
                try:
                    csv_file.close()
                    self._imu_csv_file = None
                except Exception as exc:
                    errors["imu"].append(f"CSV close: {type(exc).__name__}: {exc}")
            self._started = any((self._gps_server, self._imu_server,
                                 self._gps_receiver, self._imu_csv_file))
            for name, configured in (("imu", self.imu_receiver), ("gps", self.gps_receiver_module)):
                detail = "; ".join(errors[name])
                self.state.set_receiver_status(name, "error" if detail and configured else "stopped")
                if detail:
                    self.state.set_receiver_status(name, "error", detail)
            failures = [f"{name}: {detail}" for name, items in errors.items()
                        if (detail := "; ".join(items))]
            if failures:
                raise RuntimeError("telemetry cleanup failures: " + "; ".join(failures))

    async def serve_forever(self) -> None:
        await self.start()
        try:
            await asyncio.Future()
        finally:
            await self.close()

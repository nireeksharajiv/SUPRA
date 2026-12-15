"""Run the existing IMU and GPS receivers with one shared telemetry state."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Any

from websockets.asyncio.server import serve

from .state import TelemetryState


class TelemetryService:
    """Own both existing WebSocket handlers and expose their shared state.

    The receiver modules are injected to keep their validation and CSV behavior
    as the single source of truth. This service must run in the same process as
    any FastAPI application that reads ``state``.
    """

    def __init__(
        self,
        *,
        imu_receiver: Any,
        gps_receiver_module: Any,
        imu_host: str = "0.0.0.0",
        imu_port: int = 8765,
        gps_host: str = "0.0.0.0",
        gps_port: int = 8766,
        imu_log_dir: Path,
        gps_log_dir: Path,
        state: TelemetryState | None = None,
    ) -> None:
        self.imu_receiver = imu_receiver
        self.gps_receiver_module = gps_receiver_module
        self.imu_host, self.imu_port = imu_host, imu_port
        self.gps_host, self.gps_port = gps_host, gps_port
        self.imu_log_dir = Path(imu_log_dir)
        self.gps_log_dir = Path(gps_log_dir)
        self.state = state or TelemetryState()
        self._imu_server = None
        self._gps_server = None
        self._imu_csv_file = None
        self._gps_receiver = None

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

    async def start(self) -> None:
        if self._imu_server is not None or self._gps_server is not None:
            raise RuntimeError("telemetry service is already started")

        self._imu_csv_file, imu_writer = self.imu_receiver.create_csv_logger(
            self.imu_log_dir
        )
        try:
            self._gps_receiver = self.gps_receiver_module.GPSReceiver(self.gps_log_dir)
            self._gps_receiver.open_log()
            self._imu_server = await serve(
                lambda websocket: self.imu_receiver.handle_client(
                    websocket,
                    self._imu_csv_file,
                    imu_writer,
                    on_packet=self.state.update_imu,
                    on_connection=lambda connected: self.state.set_connection(
                        "imu", connected
                    ),
                ),
                self.imu_host,
                self.imu_port,
                max_size=64 * 1024,
                ping_interval=20,
                ping_timeout=20,
            )
            self._gps_server = await serve(
                lambda websocket: self._gps_receiver.handle(
                    websocket,
                    on_packet=lambda fix: self.state.update_gps(asdict(fix)),
                    on_connection=lambda connected: self.state.set_connection(
                        "gps", connected
                    ),
                ),
                self.gps_host,
                self.gps_port,
                ping_interval=20,
                ping_timeout=20,
            )
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        servers = (self._gps_server, self._imu_server)
        self._gps_server = None
        self._imu_server = None
        for server in servers:
            if server is not None:
                server.close()
        for server in servers:
            if server is not None:
                await server.wait_closed()
        if self._gps_receiver is not None:
            self._gps_receiver.close()
            self._gps_receiver = None
        if self._imu_csv_file is not None:
            self._imu_csv_file.close()
            self._imu_csv_file = None

    async def serve_forever(self) -> None:
        await self.start()
        try:
            await asyncio.Future()
        finally:
            await self.close()

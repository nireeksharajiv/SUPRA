"""Thread-safe IMU telemetry ingestion service wrapping tools/imu_receiver.py."""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import json
import logging
from pathlib import Path
import threading
from typing import Any, Deque, Optional
import sys

import anyio

from backend.schemas import (
    ImuHistoryResponse,
    ImuLatestResponse,
    ImuPacketSnapshot,
    ImuStatusResponse,
    ImuVectorReading,
)

logger = logging.getLogger("supra.backend.imu")

MAX_IMU_PAYLOAD_BYTES = 64 * 1024
DEFAULT_HISTORY_SIZE = 500
_POSITIONING_NOTE = "Raw IMU sensor telemetry only; does not provide global UAV positioning."

_IMU_IMPORT_LOCK = threading.Lock()


def _load_imu_receiver_module():
    """Import tools.imu_receiver lazily without mutating root logging configuration."""
    cached = sys.modules.get("tools.imu_receiver")
    if cached is not None:
        return cached

    with _IMU_IMPORT_LOCK:
        cached = sys.modules.get("tools.imu_receiver")
        if cached is not None:
            return cached

        root_logger = logging.getLogger()
        saved_level = root_logger.level
        saved_handlers = list(root_logger.handlers)
        guard_handler = None
        if not saved_handlers:
            guard_handler = logging.NullHandler()
            root_logger.addHandler(guard_handler)

        try:
            module = importlib.import_module("tools.imu_receiver")
        finally:
            for handler in list(root_logger.handlers):
                if handler not in saved_handlers:
                    root_logger.removeHandler(handler)
                    if handler is not guard_handler:
                        try:
                            handler.close()
                        except Exception:
                            pass
            root_logger.handlers[:] = saved_handlers
            root_logger.setLevel(saved_level)
        return module


def _format_rel_path(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


@dataclass
class ImuClientSession:
    """Per-WebSocket sequence tracking state matching tools/imu_receiver.py."""

    last_sequence: Optional[int] = None


class ImuService:
    """Inert-on-init IMU telemetry service with off-loop collision-safe CSV logging."""

    def __init__(
        self,
        *,
        repo_root: Path,
        runtime_data_dir: Optional[Path] = None,
        history_size: int = DEFAULT_HISTORY_SIZE,
        enable_csv_logging: bool = True,
        max_payload_bytes: int = MAX_IMU_PAYLOAD_BYTES,
    ) -> None:
        if history_size < 1:
            raise ValueError("history_size must be >= 1")
        if max_payload_bytes < 1:
            raise ValueError("max_payload_bytes must be >= 1")

        self._repo_root = Path(repo_root)
        self._runtime_data_dir = (
            Path(runtime_data_dir) if runtime_data_dir is not None else self._repo_root / "data"
        )
        self._history_size = int(history_size)
        self._csv_logging_enabled = bool(enable_csv_logging)
        self._max_payload_bytes = int(max_payload_bytes)

        self._state_lock = threading.Lock()
        self._file_lock = threading.Lock()

        self._active_clients: int = 0
        self._last_connected_at_utc: Optional[str] = None
        self._last_disconnected_at_utc: Optional[str] = None
        self._last_packet_at_utc: Optional[str] = None
        self._last_sequence: Optional[int] = None

        self._packets_received: int = 0
        self._packets_accepted: int = 0
        self._packets_invalid: int = 0
        self._packets_duplicate: int = 0
        self._packets_missing: int = 0
        self._last_error: Optional[str] = None

        self._latest: Optional[ImuPacketSnapshot] = None
        self._history: Deque[ImuPacketSnapshot] = deque(maxlen=self._history_size)

        self._csv_file: Any = None
        self._csv_writer: Any = None
        self._csv_path: Optional[Path] = None
        self._csv_rows_written: int = 0
        self._closed: bool = False

    def open_connection(self) -> ImuClientSession:
        """Register an active WebSocket IMU client and return per-connection state."""
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._state_lock:
            self._active_clients += 1
            self._last_connected_at_utc = now_utc
        return ImuClientSession()

    def close_connection(self, _session: ImuClientSession) -> None:
        """Unregister an active WebSocket IMU client."""
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._state_lock:
            self._active_clients = max(0, self._active_clients - 1)
            self._last_disconnected_at_utc = now_utc

    def record_connection_error(self, message: str) -> None:
        """Record a non-fatal WebSocket error message."""
        with self._state_lock:
            self._last_error = message

    def _record_invalid(self, error_message: str) -> None:
        with self._state_lock:
            self._packets_received += 1
            self._packets_invalid += 1
            self._last_error = error_message

    def _build_snapshot(self, data: dict[str, Any], received_at_utc: str) -> ImuPacketSnapshot:
        acc = data["accelerometer"]
        gyro = data["gyroscope"]
        mag = data["magnetometer"]
        return ImuPacketSnapshot(
            packet_sequence=int(data["packet_sequence"]),
            received_at_utc=received_at_utc,
            accelerometer=ImuVectorReading(
                timestamp_ns=int(acc["timestamp_ns"]),
                values=[float(v) for v in acc["values"]],
                accuracy=int(acc["accuracy"]),
            ),
            gyroscope=ImuVectorReading(
                timestamp_ns=int(gyro["timestamp_ns"]),
                values=[float(v) for v in gyro["values"]],
                accuracy=int(gyro["accuracy"]),
            ),
            magnetometer=ImuVectorReading(
                timestamp_ns=int(mag["timestamp_ns"]),
                values=[float(v) for v in mag["values"]],
                accuracy=int(mag["accuracy"]),
                bias=[float(v) for v in mag["bias"]] if "bias" in mag else None,
            ),
        )

    def _ensure_csv_open_locked(self, imu_mod: Any) -> None:
        if self._csv_file is not None and not self._csv_file.closed:
            return

        log_dir = self._runtime_data_dir / "logs" / "imu"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = log_dir / f"imu_{stamp}.csv"
        suffix = 1
        while True:
            try:
                csv_file = candidate.open("x", newline="", encoding="utf-8")
                break
            except FileExistsError:
                candidate = log_dir / f"imu_{stamp}_{suffix}.csv"
                suffix += 1

        writer = csv.DictWriter(csv_file, fieldnames=imu_mod.CSV_COLUMNS)
        writer.writeheader()
        csv_file.flush()

        self._csv_file = csv_file
        self._csv_writer = writer
        self._csv_path = candidate
        logger.info("IMU CSV logging to: %s", candidate)

    def _write_csv_sync(self, data: dict[str, Any]) -> None:
        imu_mod = _load_imu_receiver_module()
        with self._file_lock:
            if self._closed or not self._csv_logging_enabled:
                return
            self._ensure_csv_open_locked(imu_mod)
            imu_mod.write_csv_row(self._csv_writer, self._csv_file, data)
            with self._state_lock:
                self._csv_rows_written += 1

    async def handle_payload(
        self,
        raw_payload: str | bytes,
        session: ImuClientSession,
    ) -> bool:
        """Validate one WebSocket payload, update state, and log CSV off-loop.

        Returns True when the packet was accepted, False when rejected/dropped.
        """
        if isinstance(raw_payload, bytes):
            if len(raw_payload) > self._max_payload_bytes:
                self._record_invalid(
                    f"Payload size {len(raw_payload)} bytes exceeds {self._max_payload_bytes} byte limit."
                )
                return False
            try:
                raw_text = raw_payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                self._record_invalid(f"Invalid UTF-8 payload: {exc}")
                return False
        else:
            raw_bytes_len = len(raw_payload.encode("utf-8"))
            if raw_bytes_len > self._max_payload_bytes:
                self._record_invalid(
                    f"Payload size {raw_bytes_len} bytes exceeds {self._max_payload_bytes} byte limit."
                )
                return False
            raw_text = raw_payload

        try:
            imu_mod = _load_imu_receiver_module()
            parsed = json.loads(raw_text)
            validated = imu_mod.validate_message(parsed)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self._record_invalid(str(exc))
            logger.warning("Invalid IMU packet: %s", exc)
            return False

        sequence = int(validated["packet_sequence"])
        now_utc = datetime.now(timezone.utc).isoformat()
        missing = 0

        with self._state_lock:
            self._packets_received += 1
            if session.last_sequence is None:
                session.last_sequence = sequence
            elif sequence > session.last_sequence + 1:
                missing = sequence - session.last_sequence - 1
                self._packets_missing += missing
                session.last_sequence = sequence
            elif sequence <= session.last_sequence:
                self._packets_duplicate += 1
                logger.warning("Duplicate or out-of-order IMU packet: %d", sequence)
                return False
            else:
                session.last_sequence = sequence

            snapshot = self._build_snapshot(validated, now_utc)
            self._packets_accepted += 1
            self._last_sequence = sequence
            self._last_packet_at_utc = now_utc
            self._latest = snapshot
            self._history.append(snapshot)
            csv_enabled = self._csv_logging_enabled

        if missing > 0:
            logger.warning("Missing %d IMU packet(s) before sequence %d", missing, sequence)

        if csv_enabled:
            try:
                await anyio.to_thread.run_sync(self._write_csv_sync, validated)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                with self._state_lock:
                    self._last_error = msg
                logger.exception("Failed writing IMU CSV row: %s", exc)

        return True

    def prepare(self) -> None:
        """Reset shutdown flag when FastAPI lifespan starts (does not open files)."""
        with self._file_lock:
            self._closed = False

    def close(self) -> None:
        """Flush and close any open CSV file handle safely."""
        with self._file_lock:
            self._closed = True
            csv_file = self._csv_file
            self._csv_file = None
            self._csv_writer = None
            if csv_file is not None:
                try:
                    if not csv_file.closed:
                        csv_file.flush()
                        csv_file.close()
                except Exception:
                    logger.exception("Error closing IMU CSV logger.")

    def get_status(self) -> ImuStatusResponse:
        """Return thread-safe IMU connection, sequence, and CSV logging status."""
        with self._file_lock:
            csv_active = self._csv_file is not None and not self._csv_file.closed
            csv_path_obj = self._csv_path
        csv_rel = (
            _format_rel_path(csv_path_obj, self._repo_root)
            if csv_path_obj is not None
            else None
        )

        with self._state_lock:
            return ImuStatusResponse(
                connected=(self._active_clients > 0),
                active_clients=self._active_clients,
                last_connected_at_utc=self._last_connected_at_utc,
                last_disconnected_at_utc=self._last_disconnected_at_utc,
                last_packet_at_utc=self._last_packet_at_utc,
                last_sequence=self._last_sequence,
                packets_received=self._packets_received,
                packets_accepted=self._packets_accepted,
                packets_invalid=self._packets_invalid,
                packets_duplicate=self._packets_duplicate,
                packets_missing=self._packets_missing,
                history_size=len(self._history),
                history_capacity=self._history_size,
                csv_logging_enabled=self._csv_logging_enabled,
                csv_active=csv_active,
                csv_path=csv_rel,
                csv_rows_written=self._csv_rows_written,
                last_error=self._last_error,
                note=_POSITIONING_NOTE,
            )

    def get_latest(self) -> ImuLatestResponse:
        """Return the latest accepted IMU reading."""
        with self._state_lock:
            return ImuLatestResponse(
                has_telemetry=(self._latest is not None),
                connected=(self._active_clients > 0),
                latest=self._latest,
                note=_POSITIONING_NOTE,
            )

    def get_history(self, limit: int = 100) -> ImuHistoryResponse:
        """Return up to `limit` most recent accepted IMU readings."""
        bounded = max(1, min(int(limit), self._history_size))
        with self._state_lock:
            items = list(self._history)[-bounded:]
            return ImuHistoryResponse(
                connected=(self._active_clients > 0),
                total_buffered=len(self._history),
                returned_count=len(items),
                items=items,
                note=_POSITIONING_NOTE,
            )

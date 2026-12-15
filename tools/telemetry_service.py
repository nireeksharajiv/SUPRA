"""Integrated SUPRA GPS + IMU WebSocket receiver service."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from supra_core.telemetry import TelemetryService  # noqa: E402

LOG = logging.getLogger("supra.telemetry")
DEFAULT_GPS_RECEIVER = Path(
    r"D:\SUPRA_GPS_WORK\SUPRA_GPS_Implementation\SUPRA_Python\tools\gps_receiver.py"
)
DEFAULT_LOG_ROOT = Path(
    r"D:\SUPRA_GPS_WORK\SUPRA_GPS_Implementation\data\logs\telemetry"
)


def load_module_from_path(name: str, path: Path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"receiver module not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load receiver module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the existing SUPRA IMU and GPS receivers with shared telemetry state"
    )
    parser.add_argument("--imu-receiver", type=Path, default=REPO_ROOT / "tools" / "imu_receiver.py")
    parser.add_argument("--gps-receiver", type=Path, default=DEFAULT_GPS_RECEIVER)
    parser.add_argument("--imu-host", default="0.0.0.0")
    parser.add_argument("--imu-port", type=int, default=8765)
    parser.add_argument("--gps-host", default="0.0.0.0")
    parser.add_argument("--gps-port", type=int, default=8766)
    parser.add_argument("--imu-log-dir", type=Path, default=DEFAULT_LOG_ROOT / "imu")
    parser.add_argument("--gps-log-dir", type=Path, default=DEFAULT_LOG_ROOT / "gps")
    parser.add_argument("--gps-stale-after", type=float, default=30.0, metavar="SECONDS")
    parser.add_argument("--imu-stale-after", type=float, default=1.0, metavar="SECONDS")
    return parser


async def run(args: argparse.Namespace) -> None:
    imu_module = load_module_from_path("supra_imu_receiver", args.imu_receiver)
    gps_module = load_module_from_path("supra_gps_receiver", args.gps_receiver)
    from supra_core.telemetry import TelemetryState

    state = TelemetryState(
        gps_stale_after_seconds=args.gps_stale_after,
        imu_stale_after_seconds=args.imu_stale_after,
    )
    service = TelemetryService(
        imu_receiver=imu_module,
        gps_receiver_module=gps_module,
        imu_host=args.imu_host,
        imu_port=args.imu_port,
        gps_host=args.gps_host,
        gps_port=args.gps_port,
        imu_log_dir=args.imu_log_dir,
        gps_log_dir=args.gps_log_dir,
        state=state,
    )
    await service.start()
    ports = service.bound_ports
    LOG.info("IMU receiver listening on ws://%s:%s", args.imu_host, ports["imu"])
    LOG.info("GPS receiver listening on ws://%s:%s", args.gps_host, ports["gps"])
    LOG.info("IMU CSV directory: %s", args.imu_log_dir)
    LOG.info("GPS CSV directory: %s", args.gps_log_dir)
    try:
        await asyncio.Future()
    finally:
        await service.close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_parser().parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        LOG.info("Integrated telemetry service stopped")


if __name__ == "__main__":
    main()

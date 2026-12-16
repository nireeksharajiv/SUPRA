"""Telemetry-only launcher using the authoritative SupraRuntime lifecycle."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import logging
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GPS_RECEIVER_ENV = "SUPRA_GPS_RECEIVER"
LOG = logging.getLogger("supra.telemetry")


def load_module_from_path(name: str, path: Path):
    """Load an explicitly configured receiver module; no machine path is assumed."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"GPS receiver module not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load GPS receiver module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SUPRA telemetry through its shared runtime lifecycle"
    )
    configured_path = os.environ.get(GPS_RECEIVER_ENV, "").strip()
    parser.add_argument("--gps-receiver", type=Path,
                        default=Path(configured_path).expanduser() if configured_path else None,
                        help=f"external GPS receiver module path (or set {GPS_RECEIVER_ENV})")
    parser.add_argument("--gps-serial", action="store_true",
                        help="use the built-in NMEA serial receiver")
    parser.add_argument("--gps-websocket", action="store_true",
                        help="accept normalized Android GPS JSON over WebSocket")
    parser.add_argument("--gps-config", type=Path, default=ROOT / "config" / "gps_config.json",
                        help="serial GPS configuration file used with --gps-serial")
    parser.add_argument("--no-imu", action="store_true", help="disable the Android IMU WebSocket receiver")
    parser.add_argument("--imu-host", default="0.0.0.0")
    parser.add_argument("--imu-port", type=int, default=8765)
    parser.add_argument("--gps-host", default="0.0.0.0")
    parser.add_argument("--gps-port", type=int, default=8766)
    parser.add_argument("--imu-stale-after", type=float, default=1.0, metavar="SECONDS")
    parser.add_argument("--gps-stale-after", type=float, default=30.0, metavar="SECONDS")
    parser.add_argument("--imu-log-dir", type=Path, default=ROOT / "data" / "logs" / "imu")
    parser.add_argument("--gps-log-dir", type=Path, default=ROOT / "data" / "logs" / "gps")
    return parser


async def run(args: argparse.Namespace) -> None:
    from supra_core.integration.runtime import SupraRuntime

    if args.gps_serial and args.gps_websocket:
        raise ValueError("choose either --gps-serial or --gps-websocket")
    gps_module: Any | None = None
    if args.gps_receiver is not None:
        gps_module = load_module_from_path("supra_gps_receiver", args.gps_receiver)
    elif args.gps_serial:
        os.environ["SUPRA_GPS_CONFIG"] = str(args.gps_config.expanduser().resolve())
        from supra_core.telemetry import gps_receiver as gps_module
    elif args.gps_websocket:
        from supra_core.telemetry import gps_websocket as gps_module
    runtime = SupraRuntime(
        enable_imu=not args.no_imu,
        enable_camera=False,
        enable_gps=gps_module is not None,
        gps_receiver_module=gps_module,
        imu_host=args.imu_host,
        imu_port=args.imu_port,
        imu_stale_after_seconds=args.imu_stale_after,
        imu_log_dir=args.imu_log_dir,
        gps_host=args.gps_host,
        gps_port=args.gps_port,
        gps_log_dir=args.gps_log_dir,
        gps_stale_after_seconds=args.gps_stale_after,
    )
    await runtime.start()
    LOG.info("SUPRA telemetry runtime started; GPS status: %s",
             runtime.get_gps_snapshot()["status"])
    try:
        await asyncio.Future()
    finally:
        await runtime.stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    try:
        asyncio.run(run(build_parser().parse_args()))
    except KeyboardInterrupt:
        LOG.info("SUPRA telemetry runtime stopped")


if __name__ == "__main__":
    main()

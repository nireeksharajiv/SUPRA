"""Launch the integrated SUPRA Python runtime."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supra_core.integration.runtime import SupraRuntime  # noqa: E402
from tools.telemetry_service import load_module_from_path  # noqa: E402


def parse_ids(value: str) -> list[int] | None:
    if value.strip().lower() in ("all", ""):
        return None
    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("marker IDs must be comma-separated integers or 'all'") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run integrated SUPRA telemetry and inspection services")
    parser.add_argument("--no-imu", action="store_true", help="disable the IMU WebSocket receiver")
    parser.add_argument("--no-camera", action="store_true", help="disable camera and ArUco processing")
    parser.add_argument("--enable-ml", action="store_true", help="enable optional experimental binary SolNet inference")
    parser.add_argument("--stream-config", type=Path, default=ROOT / "config" / "stream_config.json")
    parser.add_argument("--camera-url", help="override stream_url from the stream configuration")
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "data" / "calibration" / "results" /
                        "20261212_180800_20261212_181749" / "camera_intrinsics.json")
    parser.add_argument("--allow-provisional", action="store_true",
                        help="explicitly allow FAIL/unknown calibration for development; poses remain provisional")
    parser.add_argument("--marker-ids", type=parse_ids, default=[2], metavar="ID[,ID...]")
    parser.add_argument("--marker-size-m", type=float, default=0.095)
    parser.add_argument("--inference-interval", type=float, default=1.0)
    parser.add_argument("--imu-host", default="0.0.0.0")
    parser.add_argument("--imu-port", type=int, default=8765)
    parser.add_argument("--imu-stale-after", type=float, default=1.0, metavar="SECONDS")
    parser.add_argument("--imu-log-dir", type=Path, default=ROOT / "data" / "logs" / "imu")
    configured_gps_receiver = os.environ.get("SUPRA_GPS_RECEIVER", "").strip()
    parser.add_argument("--enable-gps", action="store_true",
                        help="enable the built-in serial NMEA receiver (unless --gps-receiver is given)")
    parser.add_argument("--gps-receiver", type=Path,
                        default=Path(configured_gps_receiver).expanduser() if configured_gps_receiver else None,
                        help="external GPS receiver module path (or SUPRA_GPS_RECEIVER)")
    parser.add_argument("--gps-websocket", action="store_true",
                        help="accept normalized Android GPS JSON over WebSocket port 8766")
    parser.add_argument("--gps-config", type=Path, default=ROOT / "config" / "gps_config.json",
                        help="serial GPS configuration file used with --enable-gps")
    parser.add_argument("--gps-host", default="0.0.0.0")
    parser.add_argument("--gps-port", type=int, default=8766)
    parser.add_argument("--gps-stale-after", type=float, default=30.0, metavar="SECONDS")
    parser.add_argument("--gps-log-dir", type=Path, default=ROOT / "data" / "logs" / "gps")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


async def run(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    if args.gps_receiver is not None:
        gps_module = load_module_from_path("supra_gps_receiver", args.gps_receiver)
    elif args.gps_websocket:
        from supra_core.telemetry import gps_websocket as gps_module
    elif args.enable_gps:
        os.environ["SUPRA_GPS_CONFIG"] = str(args.gps_config.expanduser().resolve())
        from supra_core.telemetry import gps_receiver as gps_module
    else:
        gps_module = None
    runtime = SupraRuntime(
        enable_imu=not args.no_imu,
        enable_camera=not args.no_camera,
        enable_ml=args.enable_ml,
        stream_config=args.stream_config,
        camera_url=args.camera_url,
        calibration_path=args.calibration,
        allow_provisional=args.allow_provisional,
        marker_ids=args.marker_ids,
        marker_size_m=args.marker_size_m,
        inference_interval=args.inference_interval,
        imu_host=args.imu_host,
        imu_port=args.imu_port,
        imu_stale_after_seconds=args.imu_stale_after,
        imu_log_dir=args.imu_log_dir,
        enable_gps=args.enable_gps or gps_module is not None,
        gps_receiver_module=gps_module,
        gps_host=args.gps_host,
        gps_port=args.gps_port,
        gps_log_dir=args.gps_log_dir,
        gps_stale_after_seconds=args.gps_stale_after,
    )
    await runtime.start()
    logging.getLogger("supra.launcher").info(
        "Runtime launched. Ctrl+C stops all enabled components. "
        "Camera pose is relative to the camera."
    )
    try:
        await asyncio.Future()
    finally:
        await runtime.stop()


def main() -> None:
    args = build_parser().parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        logging.getLogger("supra.launcher").info("Shutdown requested")


if __name__ == "__main__":
    main()

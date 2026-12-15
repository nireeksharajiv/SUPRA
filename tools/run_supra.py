"""Launch the integrated SUPRA Python runtime."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supra_core.integration.runtime import SupraRuntime  # noqa: E402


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
    parser.add_argument("--enable-gps", action="store_true",
                        help="enable optional physical serial GPS (requires serial port and baud rate)")
    parser.add_argument("--gps-serial-port", help="physical GPS serial port, for example COM4")
    parser.add_argument("--gps-baud-rate", type=int,
                        help="baud rate specified by the GPS module documentation")
    parser.add_argument("--gps-read-timeout", type=float, default=1.0)
    parser.add_argument("--gps-reconnect-interval", type=float, default=3.0)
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
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


async def run(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    runtime = SupraRuntime(
        enable_imu=not args.no_imu,
        enable_gps=args.enable_gps,
        gps_serial_port=args.gps_serial_port,
        gps_baud_rate=args.gps_baud_rate,
        gps_read_timeout=args.gps_read_timeout,
        gps_reconnect_interval=args.gps_reconnect_interval,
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
    parser = build_parser()
    args = parser.parse_args()
    if args.enable_gps and (not args.gps_serial_port or args.gps_baud_rate is None):
        parser.error("--enable-gps requires --gps-serial-port and --gps-baud-rate")
    if args.gps_baud_rate is not None and args.gps_baud_rate <= 0:
        parser.error("--gps-baud-rate must be positive")
    if args.gps_read_timeout <= 0 or args.gps_reconnect_interval <= 0:
        parser.error("GPS timeout and reconnect interval must be positive")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        logging.getLogger("supra.launcher").info("Shutdown requested")


if __name__ == "__main__":
    main()

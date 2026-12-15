
import asyncio
import csv
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from supra_core.telemetry.imu_service import IMUTelemetryService

HOST = "0.0.0.0"
PORT = 8765
CSV_FLUSH_PACKET_THRESHOLD = 50
CSV_FLUSH_INTERVAL_SECONDS = 1.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "data" / "logs" / "imu"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

REQUIRED_SENSORS = (
    "accelerometer",
    "gyroscope",
    "magnetometer",
)

CSV_COLUMNS = [
    "packet_sequence",
    "received_at_utc",
    "accelerometer_timestamp_ns",
    "acc_x", "acc_y", "acc_z",
    "accelerometer_accuracy",
    "gyroscope_timestamp_ns",
    "gyro_x", "gyro_y", "gyro_z",
    "gyroscope_accuracy",
    "magnetometer_timestamp_ns",
    "mag_x", "mag_y", "mag_z",
    "mag_bias_x", "mag_bias_y", "mag_bias_z",
    "magnetometer_accuracy",
]


def _validate_vector3(values, field_name):
    """Validate a 3-element list of finite real numbers."""

    if (
        not isinstance(values, list)
        or len(values) != 3
        or not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and _is_finite_real(v)
            for v in values
        )
    ):
        raise ValueError(f"Invalid {field_name}")


def _is_finite_real(value):
    """Return whether a JSON numeric value is finite, including huge integers."""
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def validate_message(data):
    """Validate one IMU packet received from Android."""

    if not isinstance(data, dict):
        raise ValueError("Message must be a JSON object")

    sequence = data.get("packet_sequence")

    if (
        not isinstance(sequence, int)
        or isinstance(sequence, bool)
        or sequence < 1
    ):
        raise ValueError("Invalid packet sequence")

    for sensor in REQUIRED_SENSORS:
        reading = data.get(sensor)

        if not isinstance(reading, dict):
            raise ValueError(f"Missing or invalid sensor: {sensor}")

        if "values" not in reading:
            raise ValueError(f"Missing values for {sensor}")
        _validate_vector3(reading["values"], f"values for {sensor}")

        if sensor == "magnetometer" and "bias" in reading:
            _validate_vector3(reading["bias"], "bias for magnetometer")

        if "timestamp_ns" not in reading:
            raise ValueError(f"Missing timestamp for {sensor}")
        timestamp = reading["timestamp_ns"]

        if (
            not isinstance(timestamp, int)
            or isinstance(timestamp, bool)
            or timestamp < 0
        ):
            raise ValueError(f"Invalid timestamp for {sensor}")

        if "accuracy" not in reading:
            raise ValueError(f"Missing accuracy for {sensor}")
        accuracy = reading["accuracy"]

        if not isinstance(accuracy, int) or isinstance(accuracy, bool):
            raise ValueError(f"Invalid accuracy for {sensor}")

    return data


def create_csv_logger():
    """Create a uniquely named CSV file and return its writer."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    csv_path = LOG_DIR / f"imu_{stamp}.csv"
    suffix = 1
    while True:
        try:
            # Exclusive creation ensures a pre-existing log is never truncated,
            # even if the clock repeats a timestamp.
            csv_file = csv_path.open("x", newline="", encoding="utf-8")
            break
        except FileExistsError:
            csv_path = LOG_DIR / f"imu_{stamp}_{suffix}.csv"
            suffix += 1

    writer = csv.DictWriter(
        csv_file,
        fieldnames=CSV_COLUMNS
    )

    writer.writeheader()
    logging.info("CSV logging to: %s", csv_path)

    return csv_file, writer


def write_csv_row(writer, csv_file, data):
    """Write one validated packet to CSV."""

    acc = data["accelerometer"]
    gyro = data["gyroscope"]
    mag = data["magnetometer"]
    mag_bias = mag.get("bias")

    row = {
        "packet_sequence": data["packet_sequence"],
        "received_at_utc": datetime.now(timezone.utc).isoformat(),

        "accelerometer_timestamp_ns": acc["timestamp_ns"],
        "acc_x": acc["values"][0],
        "acc_y": acc["values"][1],
        "acc_z": acc["values"][2],
        "accelerometer_accuracy": acc["accuracy"],

        "gyroscope_timestamp_ns": gyro["timestamp_ns"],
        "gyro_x": gyro["values"][0],
        "gyro_y": gyro["values"][1],
        "gyro_z": gyro["values"][2],
        "gyroscope_accuracy": gyro["accuracy"],

        "magnetometer_timestamp_ns": mag["timestamp_ns"],
        "mag_x": mag["values"][0],
        "mag_y": mag["values"][1],
        "mag_z": mag["values"][2],
        "mag_bias_x": mag_bias[0] if mag_bias is not None else "",
        "mag_bias_y": mag_bias[1] if mag_bias is not None else "",
        "mag_bias_z": mag_bias[2] if mag_bias is not None else "",
        "magnetometer_accuracy": mag["accuracy"],
    }

    writer.writerow(row)


async def handle_client(websocket, csv_file, writer, telemetry_service):
    remote = websocket.remote_address
    if not telemetry_service.mark_connected():
        logging.warning("Rejecting concurrent IMU client: %s", remote)
        await websocket.close(code=1013, reason="IMU receiver already has a client")
        return
    logging.info("Phone connected: %s", remote)

    # First packet establishes the baseline for this connection.
    last_sequence = None
    packets_since_flush = 0
    last_flush = asyncio.get_running_loop().time()

    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                data = validate_message(data)

                sequence = data["packet_sequence"]

                if last_sequence is None:
                    last_sequence = sequence

                elif sequence > last_sequence + 1:
                    missing = sequence - last_sequence - 1

                    logging.warning(
                        "Missing %d packet(s): expected %d, received %d",
                        missing,
                        last_sequence + 1,
                        sequence
                    )

                    last_sequence = sequence

                elif sequence <= last_sequence:
                    logging.warning(
                        "Duplicate or out-of-order packet: %d",
                        sequence
                    )
                    continue

                else:
                    last_sequence = sequence

                # Build and commit telemetry before CSV output. All packet-derived
                # fields are validated first, so malformed packets reach neither sink.
                telemetry_service.update(data)
                write_csv_row(writer, csv_file, data)
                packets_since_flush += 1
                now = asyncio.get_running_loop().time()
                if packets_since_flush >= CSV_FLUSH_PACKET_THRESHOLD \
                        or now - last_flush >= CSV_FLUSH_INTERVAL_SECONDS:
                    csv_file.flush()
                    packets_since_flush = 0
                    last_flush = now

                acc = data["accelerometer"]["values"]
                gyro = data["gyroscope"]["values"]
                mag = data["magnetometer"]["values"]
                mag_bias = data["magnetometer"].get("bias")

                if mag_bias is not None:
                    logging.debug(
                        "SEQ %d | "
                        "ACC [%.3f, %.3f, %.3f] | "
                        "GYRO [%.4f, %.4f, %.4f] | "
                        "MAG [%.2f, %.2f, %.2f] | "
                        "MAG_BIAS [%.2f, %.2f, %.2f]",
                        sequence,
                        *acc, *gyro, *mag, *mag_bias
                    )
                else:
                    logging.debug(
                        "SEQ %d | "
                        "ACC [%.3f, %.3f, %.3f] | "
                        "GYRO [%.4f, %.4f, %.4f] | "
                        "MAG [%.2f, %.2f, %.2f]",
                        sequence,
                        *acc, *gyro, *mag
                    )

            except (json.JSONDecodeError, TypeError, ValueError, OverflowError) as error:
                logging.warning(
                    "Invalid sensor packet: %s",
                    error
                )

    except ConnectionClosed:
        logging.info("Phone disconnected: %s", remote)
    finally:
        try:
            csv_file.flush()
        finally:
            telemetry_service.mark_disconnected()


async def serve_receiver(telemetry_service, host=HOST, port=PORT, stop_event=None):
    """Serve IMU packets using the caller-owned shared telemetry instance."""
    csv_file, writer = create_csv_logger()

    try:
        async with serve(
            lambda websocket: handle_client(
                websocket,
                csv_file,
                writer,
                telemetry_service
            ),
            host,
            port,
            max_size=64 * 1024,
            ping_interval=20,
            ping_timeout=20,
        ) as server:
            bound_port = server.sockets[0].getsockname()[1] if server.sockets else port
            logging.info(
                "Listening on ws://%s:%d",
                host,
                bound_port
            )
            logging.info("Waiting for phone connection...")

            if stop_event is None:
                await asyncio.Future()
            else:
                await stop_event.wait()

    finally:
        try:
            csv_file.flush()
        finally:
            csv_file.close()
        logging.info("CSV file closed.")


async def main(telemetry_service=None):
    """Standalone entry point; integrated callers inject their shared service."""
    logging.info("Starting SUPRA IMU receiver...")
    service = telemetry_service or IMUTelemetryService()
    await serve_receiver(service)


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        logging.info("Receiver stopped.")

import asyncio
import json
from datetime import datetime, timezone
from urllib.parse import urlencode

from websockets.asyncio.client import connect

PHONE_IP = "172.16.10.97"
PHONE_PORT = 8080
SUPRA_WS = "ws://127.0.0.1:8000/ws/telemetry"

SENSOR_TYPES = {
    "android.sensor.accelerometer": "accelerometer",
    "android.sensor.gyroscope": "gyroscope",
    "android.sensor.magnetic_field": "magnetometer",
}

sensor_query = urlencode({
    "types": json.dumps(list(SENSOR_TYPES.keys()))
})

SENSOR_WS = (
    f"ws://{PHONE_IP}:{PHONE_PORT}/sensors/connect?{sensor_query}"
)


async def main():
    latest = {}
    updated = set()
    sequence = 0

    print("Connecting to SUPRA backend...")

    async with connect(SUPRA_WS) as supra:
        print("SUPRA backend connected.")

        async with connect(SENSOR_WS) as phone:
            print("Android SensorServer connected.")
            print("Waiting for all three sensors...")

            async for message in phone:
                try:
                    reading = json.loads(message)

                    sensor_type = reading.get("type")
                    sensor_name = SENSOR_TYPES.get(sensor_type)

                    if sensor_name is None:
                        continue

                    values = reading.get("values", [])

                    if len(values) != 3:
                        continue

                    latest[sensor_name] = {
                        "timestamp_ns": int(reading["timestamp"]),
                        "values": [float(v) for v in values],
                        "accuracy": int(reading["accuracy"]),
                    }

                    updated.add(sensor_name)

                    if len(latest) < 3 or len(updated) < 3:
                        continue

                    sequence += 1

                    packet = {
                        "packet_sequence": sequence,
                        "received_at_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "accelerometer": latest["accelerometer"],
                        "gyroscope": latest["gyroscope"],
                        "magnetometer": latest["magnetometer"],
                    }

                    await supra.send(json.dumps(packet))
                    updated.clear()

                    if sequence == 1 or sequence % 25 == 0:
                        print(
                            f"Packets forwarded: {sequence} | "
                            f"Accel: {latest['accelerometer']['values']} | "
                            f"Gyro: {latest['gyroscope']['values']} | "
                            f"Mag: {latest['magnetometer']['values']}"
                        )

                except (ValueError, KeyError, TypeError) as exc:
                    print(f"Skipped invalid sensor message: {exc}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nSensor bridge stopped.")

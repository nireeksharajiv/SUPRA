import asyncio
import json
from urllib.parse import urlencode
from websockets.asyncio.client import connect

sensors = [
    "android.sensor.accelerometer",
    "android.sensor.gyroscope",
    "android.sensor.magnetic_field",
]

url = "ws://172.16.10.97:8080/sensors/connect?" + urlencode({
    "types": json.dumps(sensors)
})

async def main():
    async with connect(url) as ws:
        print("CONNECTED TO SENSOR SERVER")
        for _ in range(6):
            message = await ws.recv()
            print(message)

asyncio.run(main())

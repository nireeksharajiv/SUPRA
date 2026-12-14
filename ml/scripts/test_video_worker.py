
import time
import cv2
import numpy as np

from src.video.stream_reader import FramePacket
from ml.video_worker import SUPRAVideoWorker


class FakeReader:
    """Provides one simulated camera frame."""

    def __init__(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[:] = (100, 150, 100)

        success, encoded = cv2.imencode(".jpg", image)

        if not success:
            raise RuntimeError("Could not encode test image")

        self.packet = FramePacket(
            jpeg=encoded.tobytes(),
            seq=1,
            arrival_time=time.time(),
            arrival_mono=time.perf_counter(),
            size_bytes=len(encoded),
        )

    def get_latest(self, newer_than=0, timeout=None):
        if self.packet.seq > newer_than:
            return self.packet

        if timeout:
            time.sleep(min(timeout, 0.1))

        return None


class FakeClassifier:
    """Returns a controlled result without loading a trained model."""

    def classify_frame(self, frame):
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (480, 640, 3)

        return {
            "predicted_class": None,
            "raw_prediction": "clean",
            "confidence": 99.0,
            "status": "untrained_demo",
            "model_trained": False,
            "inference_time_ms": 5.0,
            "probabilities": {
                "clean": 99.0,
                "dusty": 0.5,
                "damaged": 0.5,
            },
        }


def main():
    reader = FakeReader()
    classifier = FakeClassifier()

    worker = SUPRAVideoWorker(
        reader=reader,
        classifier=classifier,
        inference_interval=0.0,
    )

    worker.start()

    try:
        result = None

        for _ in range(30):
            result = worker.get_latest_result()

            if result is not None:
                break

            time.sleep(0.1)

        if result is None:
            raise RuntimeError("Worker did not produce a result")

        print("\nWorker test successful")
        print("Frame sequence:", result["frame_seq"])
        print("Prediction:", result["prediction"])
        print("Worker status:", worker.get_status())

    finally:
        worker.stop()


if __name__ == "__main__":
    main()

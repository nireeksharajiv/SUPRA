
import logging
import threading
import time
from typing import Optional

from src.video.stream_reader import decode_jpeg
from ml.inference import SUPRAClassifier

logger = logging.getLogger(__name__)


class SUPRAVideoWorker:
    """
    Independent ML worker that consumes frames from an existing StreamReader.

    It does not modify or control the camera stream.
    """

    def __init__(
        self,
        reader,
        classifier: Optional[SUPRAClassifier] = None,
        inference_interval: float = 1.0,
    ):
        self.reader = reader
        self.classifier = classifier or SUPRAClassifier(
            allow_untrained=False
        )

        self.inference_interval = max(0.0, inference_interval)

        self._stop_event = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

        self._last_seq = 0
        self._latest_result = None
        self._last_error = None

    def start(self):
        """Start the ML worker in a separate background thread."""

        if self._thread and self._thread.is_alive():
            logger.warning("ML worker is already running.")
            return

        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._run,
            name="SUPRA-ML-Worker",
            daemon=True,
        )

        self._thread.start()
        logger.info("SUPRA ML worker started.")

    def stop(self, timeout: float = 5.0):
        """Stop the ML worker without stopping the camera reader."""

        self._stop_event.set()

        if self._thread:
            self._thread.join(timeout=timeout)

        logger.info("SUPRA ML worker stopped.")

    def _run(self):
        """Continuously process new frames."""

        last_inference_time = 0.0

        while not self._stop_event.is_set():

            packet = self.reader.get_latest(
                newer_than=self._last_seq,
                timeout=1.0,
            )

            if packet is None:
                continue

            # Mark this sequence as consumed.
            self._last_seq = packet.seq

            # Limit ML inference frequency.
            elapsed = time.monotonic() - last_inference_time
            remaining = self.inference_interval - elapsed

            if remaining > 0:
                if self._stop_event.wait(remaining):
                    break

            try:
                # Decode original JPEG bytes into an OpenCV BGR frame.
                frame = decode_jpeg(packet.jpeg)

                if frame is None:
                    raise ValueError(
                        f"Could not decode frame {packet.seq}"
                    )

                # Run ML classification.
                prediction = self.classifier.classify_frame(frame)

                result = {
                    "frame_seq": packet.seq,
                    "frame_arrival_time": packet.arrival_time,
                    "frame_arrival_mono": packet.arrival_mono,
                    "prediction": prediction,
                    "worker_time": time.time(),
                }

                with self._lock:
                    self._latest_result = result
                    self._last_error = None

                last_inference_time = time.monotonic()

                logger.info(
                    "Frame %d | Status: %s | Class: %s | Confidence: %.2f%%",
                    packet.seq,
                    prediction["status"],
                    prediction["raw_prediction"],
                    prediction["confidence"],
                )

            except Exception as exc:
                error_message = str(exc)

                with self._lock:
                    self._last_error = error_message

                logger.exception(
                    "ML inference failed for frame %d",
                    packet.seq,
                )

    def get_latest_result(self):
        """Return the latest ML result safely."""

        with self._lock:
            return self._latest_result

    def get_status(self):
        """Return worker status and latest processed frame."""

        with self._lock:
            return {
                "running": (
                    self._thread is not None
                    and self._thread.is_alive()
                ),
                "last_frame_seq": self._last_seq,
                "latest_result": self._latest_result,
                "last_error": self._last_error,
            }

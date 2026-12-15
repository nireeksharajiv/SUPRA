"""
SUPRA - independent ML worker for the live camera stream.

Timing model
------------
* The worker only READS the StreamReader's latest-frame slot (get_latest never
  removes or blocks the frame), so ML inference can never block or slow camera
  acquisition, and nothing ever queues.
* Each cycle first waits out the inference interval and only THEN fetches the
  newest frame, so every result belongs to the freshest frame available when
  inference started (no stale frame held across the wait).
* All monotonic times use time.perf_counter, the same clock as
  FramePacket.arrival_mono, so ages and latencies are directly comparable.
"""

import logging
import threading
import time
from typing import Optional

from src.video.stream_reader import decode_jpeg
from ml.inference import SUPRAClassifier

logger = logging.getLogger(__name__)

CLOCK = time.perf_counter          # same clock as FramePacket.arrival_mono
ERROR_LOG_EVERY = 50               # repeated identical errors: one log line per N


class SUPRAVideoWorker:
    """
    Independent ML worker that consumes frames from an existing StreamReader.

    It does not modify or control the camera stream. ``classifier`` may be any
    object with ``classify_frame(bgr_frame) -> dict`` (SUPRAClassifier or
    SolNetBinaryClassifier).
    """

    def __init__(
        self,
        reader,
        classifier: Optional[SUPRAClassifier] = None,
        inference_interval: float = 1.0,
        frame_wait_timeout: float = 1.0,
    ):
        self.reader = reader
        self.classifier = classifier or SUPRAClassifier(
            allow_untrained=False
        )

        self.inference_interval = max(0.0, inference_interval)
        self.frame_wait_timeout = max(0.01, frame_wait_timeout)

        self._stop_event = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

        self._last_seq = 0
        self._latest_result = None
        self._last_error = None
        self._inferences = 0
        self._errors = 0
        self._frames_skipped = 0
        self._error_counts = {}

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
        """Stop the ML worker and report whether its thread actually ended."""

        self._stop_event.set()

        if self._thread:
            self._thread.join(timeout=timeout)
        stopped = self._thread is None or not self._thread.is_alive()

        if stopped:
            logger.info("SUPRA ML worker stopped.")
        else:
            logger.warning("SUPRA ML worker did not stop within %.1f seconds.", timeout)
        return stopped

    def _run(self):
        """Wait out the interval, then classify the newest unprocessed frame."""

        last_inference_start = None

        while not self._stop_event.is_set():

            # 1) Rate limit FIRST, so the frame fetched afterwards is the newest.
            if last_inference_start is not None:
                remaining = self.inference_interval - (CLOCK() - last_inference_start)
                if remaining > 0 and self._stop_event.wait(remaining):
                    break

            # 2) Newest frame newer than the last processed one (latest-frame slot,
            #    read-only: the camera thread is never blocked or slowed).
            packet = self.reader.get_latest(
                newer_than=self._last_seq,
                timeout=self.frame_wait_timeout,
            )
            if packet is None:
                continue

            skipped = packet.seq - self._last_seq - 1 if self._last_seq else 0
            with self._lock:
                self._last_seq = packet.seq
                self._frames_skipped += max(0, skipped)

            t_start = CLOCK()
            last_inference_start = t_start
            try:
                frame = decode_jpeg(packet.jpeg)
                if frame is None:
                    raise ValueError(f"Could not decode frame {packet.seq}")
                t_decoded = CLOCK()

                prediction = self.classifier.classify_frame(frame)
                t_end = CLOCK()

                result = {
                    "frame_seq": packet.seq,
                    "frame_part_index": getattr(packet, "part_index", 0),
                    "frame_arrival_time": packet.arrival_time,
                    "frame_arrival_mono": packet.arrival_mono,
                    "frames_in_read": getattr(packet, "frames_in_read", 1),
                    "frames_skipped_before": max(0, skipped),
                    "prediction": prediction,
                    "worker_time": time.time(),
                    "clock": "perf_counter",
                    "inference_started_mono": t_start,
                    "inference_finished_mono": t_end,
                    "frame_age_at_start_ms": round((t_start - packet.arrival_mono) * 1000, 2),
                    "decode_ms": round((t_decoded - t_start) * 1000, 2),
                    "classify_ms": round((t_end - t_decoded) * 1000, 2),
                    "model_inference_ms": prediction.get("inference_time_ms"),
                    "arrival_to_result_ms": round((t_end - packet.arrival_mono) * 1000, 2),
                }

                with self._lock:
                    self._latest_result = result
                    self._last_error = None
                    self._inferences += 1

                logger.info(
                    "Frame %d | Status: %s | Class: %s | Confidence: %.2f%% | %.1f ms after arrival",
                    packet.seq,
                    prediction["status"],
                    prediction["raw_prediction"],
                    prediction["confidence"],
                    result["arrival_to_result_ms"],
                )

            except Exception as exc:
                self._record_error(packet.seq, exc)

    def _record_error(self, seq, exc):
        message = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self._last_error = message
            self._errors += 1
            count = self._error_counts.get(message, 0) + 1
            self._error_counts[message] = count
        if count == 1:
            logger.exception("ML inference failed for frame %d", seq)
        elif count % ERROR_LOG_EVERY == 0:
            logger.error("ML inference failed for frame %d (%d times so far): %s", seq, count, message)

    @staticmethod
    def _with_ages(result, now):
        if result is None:
            return None
        aged = dict(result)
        aged["result_age_s"] = round(now - result["inference_finished_mono"], 3)
        aged["frame_age_s"] = round(now - result["frame_arrival_mono"], 3)
        return aged

    def get_latest_result(self):
        """Latest ML result (a copy) with result_age_s / frame_age_s computed now."""

        with self._lock:
            result = self._latest_result
        return self._with_ages(result, CLOCK())

    def get_status(self):
        """Return worker status and latest processed frame."""

        with self._lock:
            status = {
                "running": (
                    self._thread is not None
                    and self._thread.is_alive()
                ),
                "last_frame_seq": self._last_seq,
                "latest_result": self._latest_result,
                "last_error": self._last_error,
                "inferences_completed": self._inferences,
                "inference_errors": self._errors,
                "frames_skipped_total": self._frames_skipped,
                "inference_interval_s": self.inference_interval,
            }
        status["latest_result"] = self._with_ages(status["latest_result"], CLOCK())
        return status

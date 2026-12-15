"""Application runtime composing the existing SUPRA Python components."""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

from supra_core.integration.state import IntegrationState
from supra_core.telemetry.imu_service import IMUTelemetryService
from supra_core.telemetry.serial_gps_service import SerialGPSTelemetryService

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("supra.integration")


def _utc_from_epoch(value: float) -> str:
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


class SupraRuntime:
    """Owns one IMU service plus camera, detection, pose and optional ML workers.

    Camera acquisition remains in StreamReader's thread. Detection/pose run in a
    separate consumer thread. Existing ML inference has its own worker thread.
    The asyncio loop only hosts the WebSocket receiver and lifecycle tasks.
    """

    def __init__(
        self,
        *,
        enable_imu: bool = True,
        enable_gps: bool = False,
        gps_serial_port: str | None = None,
        gps_baud_rate: int | None = None,
        gps_read_timeout: float = 1.0,
        gps_reconnect_interval: float = 3.0,
        gps_stale_after_seconds: float = 2.0,
        enable_camera: bool = True,
        enable_ml: bool = False,
        stream_config: str | Path = ROOT / "config" / "stream_config.json",
        camera_url: str | None = None,
        calibration_path: str | Path = ROOT / "data" / "calibration" / "results"
        / "20261212_180800_20261212_181749" / "camera_intrinsics.json",
        allow_provisional: bool = False,
        marker_ids: list[int] | None = None,
        marker_size_m: float = 0.095,
        inference_interval: float = 1.0,
        imu_host: str = "0.0.0.0",
        imu_port: int = 8765,
        camera_frame_stale_after_seconds: float = 1.0,
        aruco_stale_after_seconds: float = 1.0,
        pose_stale_after_seconds: float = 1.0,
        imu_shutdown_timeout_seconds: float = 5.0,
        reader_factory: Callable[..., Any] | None = None,
        detector_factory: Callable[..., Any] | None = None,
        camera_model_factory: Callable[..., Any] | None = None,
        pose_estimator_factory: Callable[..., Any] | None = None,
        classifier_factory: Callable[[], Any] | None = None,
        worker_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.enable_imu = enable_imu
        self.enable_gps = enable_gps
        self.gps_serial_port = gps_serial_port
        self.gps_baud_rate = gps_baud_rate
        self.gps_read_timeout = gps_read_timeout
        self.gps_reconnect_interval = gps_reconnect_interval
        if enable_gps and (not gps_serial_port or gps_baud_rate is None):
            raise ValueError("enabled GPS requires --gps-serial-port and --gps-baud-rate")
        self.enable_camera = enable_camera
        self.enable_ml = enable_ml
        self.stream_config = Path(stream_config)
        self.camera_url = camera_url
        self.calibration_path = Path(calibration_path) if calibration_path else None
        self.allow_provisional = allow_provisional
        self.marker_ids = marker_ids
        self.marker_size_m = marker_size_m
        self.inference_interval = inference_interval
        self.imu_host, self.imu_port = imu_host, imu_port
        if isinstance(imu_shutdown_timeout_seconds, bool) \
                or not isinstance(imu_shutdown_timeout_seconds, (int, float)) \
                or not math.isfinite(imu_shutdown_timeout_seconds) \
                or imu_shutdown_timeout_seconds <= 0:
            raise ValueError("imu_shutdown_timeout_seconds must be a positive finite number")
        self.imu_shutdown_timeout_seconds = float(imu_shutdown_timeout_seconds)
        self.reader_factory, self.detector_factory = reader_factory, detector_factory
        self.camera_model_factory = camera_model_factory
        self.pose_estimator_factory = pose_estimator_factory
        self.classifier_factory, self.worker_factory = classifier_factory, worker_factory

        self.state = IntegrationState(
            camera_frame_stale_after_seconds=camera_frame_stale_after_seconds,
            aruco_stale_after_seconds=aruco_stale_after_seconds,
            pose_stale_after_seconds=pose_stale_after_seconds,
            gps_stale_after_seconds=gps_stale_after_seconds,
        )
        self.imu_service: IMUTelemetryService | None = None
        self.gps_service: SerialGPSTelemetryService | None = None
        self.reader = None
        self.detector = None
        self.pose_estimator = None
        self.ml_worker = None
        self._imu_task: asyncio.Task | None = None
        self._imu_stop: asyncio.Event | None = None
        self._camera_stop = threading.Event()
        self._camera_thread: threading.Thread | None = None
        self._ml_monitor_thread: threading.Thread | None = None
        self._processed_frames = 0
        self._frames_skipped = 0
        self._process_times: deque[float] = deque()
        self._last_camera_error: str | None = None
        self._ml_model_type = "solnet_binary"
        self._ml_model_path: str | None = None
        self._started = False
        self._shutdown_lock = asyncio.Lock()
        self._shutdown_errors: dict[str, str] = {}

    async def start(self) -> None:
        if self._started:
            raise RuntimeError("SUPRA runtime is already started")
        self._started = True
        self._camera_stop.clear()
        self.state.set_system_status("running")
        self.state.update_imu({
            "connected": False, "fresh": False, "last_packet_age_ms": None,
            "telemetry": None,
        }, enabled=self.enable_imu)
        self.state.set_gps_connection(False, enabled=self.enable_gps)
        self.state.set_component("imu", "starting" if self.enable_imu else "disabled")
        self.state.set_component("gps", "starting" if self.enable_gps else "disabled")
        self.state.set_component("camera", "starting" if self.enable_camera else "disabled")
        self.state.set_component("aruco", "starting" if self.enable_camera else "disabled")
        self.state.set_component("pose", "starting" if self.enable_camera else "disabled")
        self.state.set_component("ml", "starting" if self.enable_ml else "disabled")

        if self.enable_imu:
            try:
                # This is the one shared service instance passed into the receiver.
                self.imu_service = IMUTelemetryService()
                from tools.imu_receiver import serve_receiver

                self._imu_stop = asyncio.Event()
                self._imu_task = asyncio.create_task(
                    serve_receiver(self.imu_service, self.imu_host, self.imu_port,
                                   self._imu_stop),
                    name="supra-imu-websocket",
                )
                self._imu_task.add_done_callback(self._imu_finished)
                self.state.set_component("imu", "running", details={"port": self.imu_port})
                logger.info("IMU receiver starting on %s:%d", self.imu_host, self.imu_port)
            except Exception as exc:
                self.state.set_component("imu", "error", f"{type(exc).__name__}: {exc}")
                logger.exception("IMU component failed to start")

        if self.enable_gps:
            try:
                self.gps_service = SerialGPSTelemetryService(
                    self.gps_serial_port, self.gps_baud_rate,
                    read_timeout=self.gps_read_timeout,
                    reconnect_interval=self.gps_reconnect_interval,
                    on_reading=self.state.update_gps,
                    on_connection=lambda connected, error=None: self.state.set_gps_connection(
                        connected, error, enabled=True
                    ),
                )
                await self.gps_service.start()
                self.state.set_component("gps", "waiting", details={
                    "serial_port": self.gps_serial_port,
                    "baud_rate": self.gps_baud_rate,
                })
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.state.set_gps_connection(False, message, enabled=True)
                self.state.set_component("gps", "error", message)
                logger.exception("GPS component failed to start; continuing without GPS")

        if self.enable_camera:
            self._start_camera()
        if self.enable_ml:
            camera_status = self.state.get_system_snapshot()["components"]["camera"]["status"]
            if self.reader is not None and camera_status == "running":
                # Checkpoint loading can be slow; keep the asyncio IMU loop responsive.
                await asyncio.to_thread(self._start_ml)
            else:
                self.state.update_ml(None, "ML requires an available camera pipeline",
                                     enabled=True, running=False,
                                     model_type=self._ml_model_type, model_status="error")

    def _imu_finished(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            message = f"{type(error).__name__}: {error}"
            self.state.set_component("imu", "error", message)
            logger.error("IMU receiver stopped: %s", message)

    def _start_camera(self) -> None:
        reader_start_attempted = False
        try:
            config = json.loads(self.stream_config.read_text(encoding="utf-8"))
            url = self.camera_url or config.get("stream_url")
            if not isinstance(url, str) or not url:
                raise ValueError("camera stream_url is missing from configuration")
            if self.reader_factory:
                self.reader = self.reader_factory(url)
            else:
                from src.video.stream_reader import StreamReader
                self.reader = StreamReader(url)

            if self.detector_factory:
                self.detector = self.detector_factory(allowed_ids=self.marker_ids)
            else:
                from src.markers.aruco_detector import ArucoMarkerDetector
                self.detector = ArucoMarkerDetector(allowed_ids=self.marker_ids)
            self.state.set_component("aruco", "running")

            calibration_status = "unavailable"
            calibration_accepted = False
            pose_error = "Camera calibration is not configured"
            if self.calibration_path is not None:
                try:
                    if self.camera_model_factory:
                        model = self.camera_model_factory(
                            self.calibration_path,
                            allow_provisional=self.allow_provisional,
                        )
                    else:
                        from src.markers.aruco_pose import CameraModel
                        model = CameraModel.from_intrinsics_file(
                            self.calibration_path,
                            allow_provisional=self.allow_provisional,
                        )
                    if self.pose_estimator_factory:
                        self.pose_estimator = self.pose_estimator_factory(
                            model, marker_size_m=self.marker_size_m,
                        )
                    else:
                        from src.markers.aruco_pose import ArucoPoseEstimator
                        self.pose_estimator = ArucoPoseEstimator(
                            model, marker_size_m=self.marker_size_m,
                        )
                    calibration_status = model.quality_status
                    calibration_accepted = model.accepted
                    pose_error = None
                    self.state.set_component("pose", "running", details={
                        "calibration_status": calibration_status,
                        "calibration_accepted": calibration_accepted,
                    })
                    if not model.accepted:
                        logger.warning("Using provisional camera calibration; poses are not validated")
                except Exception as exc:
                    calibration_status = "provisional_refused" if not self.allow_provisional else "error"
                    pose_error = f"{type(exc).__name__}: {exc}"
                    self.state.set_component("pose", "error", pose_error, {
                        "calibration_status": calibration_status,
                    })
                    logger.error("Pose estimation unavailable: %s", pose_error)
            else:
                self.state.set_component("pose", "unavailable", pose_error)

            self._calibration_status = calibration_status
            self._calibration_accepted = calibration_accepted
            self._pose_error = pose_error
            self.state.update_camera({"enabled": True, "connected": False,
                                      "stream_state": "CONNECTING", "stream_url": url})
            reader_start_attempted = True
            self.reader.start()
            self._camera_thread = threading.Thread(
                target=self._camera_loop, name="SUPRA-Camera-Processor", daemon=True,
            )
            self._camera_thread.start()
            self.state.set_component("camera", "running", details={"stream_url": url})
            logger.info("Camera pipeline started for %s", url)

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            cleanup_errors = self._cleanup_partial_camera_start(reader_start_attempted)
            if cleanup_errors:
                message = f"{message}; cleanup failed: {'; '.join(cleanup_errors)}"
                self._shutdown_errors["camera"] = message
                self.state.set_system_status("degraded")
            self.state.set_component("camera", "error", message)
            self.state.set_component("aruco", "error", message)
            logger.exception("Camera component failed to start")
            if self.enable_ml:
                self.state.update_ml(None, message, enabled=True, running=False,
                                     model_type=self._ml_model_type, model_status="error",
                                     model_path=self._ml_model_path)

    def _cleanup_partial_camera_start(self, reader_start_attempted: bool) -> list[str]:
        """Stop camera resources that may have started before pipeline setup failed."""
        errors = []
        camera_thread = self._camera_thread
        thread_started = camera_thread is not None and camera_thread.is_alive()
        if reader_start_attempted or thread_started:
            self._camera_stop.set()
            if self.reader is not None:
                try:
                    result = self.reader.stop()
                    if result is False:
                        raise TimeoutError("camera reader did not stop before its timeout")
                    reader_thread = getattr(self.reader, "_thread", None)
                    if reader_thread is not None and reader_thread.is_alive():
                        raise TimeoutError("camera reader thread is still alive after stop")
                except Exception as exc:
                    errors.append(f"camera reader: {type(exc).__name__}: {exc}")
            if camera_thread is not None and camera_thread is threading.current_thread():
                errors.append("camera processor: cannot join the current thread")
            elif camera_thread is not None and camera_thread.ident is None:
                # Thread.start() failed before a native thread was created.
                self._camera_thread = None
            elif camera_thread is not None:
                try:
                    camera_thread.join(3.0)
                    if camera_thread.is_alive():
                        raise TimeoutError("camera processor thread is still alive after 3s")
                except Exception as exc:
                    errors.append(f"camera processor: {type(exc).__name__}: {exc}")
        return errors

    def _start_ml(self) -> None:
        try:
            from ml.config import get_solnet_binary_live_model_path
            self._ml_model_path = str(get_solnet_binary_live_model_path())
        except Exception as exc:
            logger.warning("Could not resolve configured ML checkpoint: %s", exc)
        self.state.set_component("ml", "loading", details={
            "model_type": self._ml_model_type, "model_path": self._ml_model_path,
        })
        self.state.update_ml(None, enabled=True, running=False,
                             model_type=self._ml_model_type, model_status="loading",
                             model_path=self._ml_model_path)
        try:
            if self.classifier_factory:
                classifier = self.classifier_factory()
            else:
                from ml.inference import SolNetBinaryClassifier
                classifier = SolNetBinaryClassifier()
            self._ml_model_type = getattr(classifier, "model_type", self._ml_model_type)
            classifier_path = getattr(classifier, "model_path", None)
            self._ml_model_path = str(classifier_path) if classifier_path is not None else None
            if self.worker_factory:
                self.ml_worker = self.worker_factory(
                    self.reader, classifier=classifier,
                    inference_interval=self.inference_interval,
                )
            else:
                from ml.video_worker import SUPRAVideoWorker
                self.ml_worker = SUPRAVideoWorker(
                    self.reader, classifier=classifier,
                    inference_interval=self.inference_interval,
                )
            self.ml_worker.start()
            self.state.update_ml(None, enabled=True, running=True,
                                 model_type=self._ml_model_type, model_path=self._ml_model_path)
            self._ml_monitor_thread = threading.Thread(
                target=self._ml_monitor_loop, name="SUPRA-ML-Monitor", daemon=True,
            )
            self._ml_monitor_thread.start()
            logger.info("Optional SolNet binary inference worker started")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.state.update_ml(None, message, enabled=True, running=False,
                                 model_type=self._ml_model_type, model_status="error",
                                 model_path=self._ml_model_path)
            logger.exception("Optional ML component failed to start; other services continue")

    def _ml_monitor_loop(self) -> None:
        while not self._camera_stop.wait(0.25):
            try:
                status = self.ml_worker.get_status()
                self.state.update_ml(
                    status.get("latest_result"), error=status.get("last_error"),
                    enabled=True, running=status.get("running", False),
                    model_type=self._ml_model_type,
                    model_status="ready" if status.get("running") else "error",
                    model_path=self._ml_model_path,
                )
            except Exception as exc:
                self.state.update_ml(None, f"{type(exc).__name__}: {exc}", enabled=True,
                                     model_type=self._ml_model_type, model_status="error",
                                     model_path=self._ml_model_path)

    def _camera_loop(self) -> None:
        from src.markers.aruco_pose import ImageSizeMismatchError
        from src.video.stream_reader import decode_jpeg

        last_seq = 0
        while not self._camera_stop.is_set():
            try:
                packet = self.reader.get_latest(newer_than=last_seq, timeout=0.25)
                stats = self.reader.stats()
                history = self.reader.arrival_history()
                now_mono = time.perf_counter()
                received_fps = sum(1 for item in history if now_mono - item[1] <= 2.0) / 2.0
                self.state.update_camera({
                    "enabled": True,
                    "connected": self.reader.is_connected,
                    "stream_state": self.reader.state,
                    "received_fps": received_fps,
                    "frames_received": stats.get("frames_received", 0),
                    "last_stream_error": stats.get("last_error"),
                    "buffer_peak_bytes": stats.get("buffer_peak_bytes"),
                    **({
                        "frame_arrival_monotonic_s": packet.arrival_mono,
                        "last_frame_arrival_utc": _utc_from_epoch(packet.arrival_time),
                    } if packet is not None else {}),
                })
                if packet is None:
                    continue

                self._frames_skipped += max(0, packet.seq - last_seq - 1)
                last_seq = packet.seq
                frame = decode_jpeg(packet.jpeg)
                if frame is None:
                    raise ValueError(f"Could not decode camera frame {packet.seq}")
                result = self.detector.detect(frame)
                detections = [{
                    "marker_id": marker.marker_id,
                    "center_px": marker.center.tolist(),
                    "corners_px": marker.corners.tolist(),
                    "area_px": marker.area_px,
                    "mean_side_px": marker.mean_side_px,
                } for marker in result.markers]

                poses = None
                pose_error = self._pose_error
                frame_size_ok = None
                if self.pose_estimator is not None:
                    try:
                        pose_results = self.pose_estimator.estimate(result)
                        poses = [{
                            "marker_id": pose.marker_id, "valid": pose.valid,
                            "status": pose.status, "detail": pose.detail,
                            "coordinate_frame": "camera", "units": "metres",
                            "calibration_accepted": pose.calibration_accepted,
                            "tvec_m": pose.tvec_m.tolist() if pose.tvec_m is not None else None,
                            "rvec_rad": pose.rvec.tolist() if pose.rvec is not None else None,
                            "distance_m": pose.distance_m,
                            "reprojection_rms_px": pose.reprojection_rms_px,
                            "reprojection_max_px": pose.reprojection_max_px,
                            "ambiguity_ratio": pose.ambiguity_ratio,
                        } for pose in pose_results]
                        frame_size_ok = True
                        pose_error = None
                    except ImageSizeMismatchError as exc:
                        poses = None
                        frame_size_ok = False
                        pose_error = str(exc)
                    except Exception as exc:
                        poses = None
                        pose_error = f"{type(exc).__name__}: {exc}"

                self._processed_frames += 1
                self._process_times.append(time.perf_counter())
                while self._process_times and time.perf_counter() - self._process_times[0] > 2.0:
                    self._process_times.popleft()
                processing_fps = len(self._process_times) / 2.0
                self._last_camera_error = None
                self.state.update_vision(
                    frame_seq=packet.seq, arrival_utc=_utc_from_epoch(packet.arrival_time),
                    detections=detections, ignored_count=len(result.ignored),
                    rejected_count=len(result.rejected), detection_ms=result.elapsed_ms,
                    poses=poses, pose_error=pose_error, frame_size_ok=frame_size_ok,
                    calibration_status=self._calibration_status,
                    calibration_accepted=self._calibration_accepted,
                    processing_fps=processing_fps,
                    frames_processed=self._processed_frames,
                    frames_skipped=self._frames_skipped,
                )
            except Exception as exc:
                self._last_camera_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Camera processing failed; awaiting the next frame")
                self.state.set_component("aruco", "error", self._last_camera_error)
                self._camera_stop.wait(0.1)

    async def stop(self) -> None:
        async with self._shutdown_lock:
            if not self._started:
                return
            self.state.set_system_status("stopping")
            self._camera_stop.set()
            unconfirmed: set[str] = set()

            async def stop_service(name: str, service: Any, failure_status: str) -> None:
                if service is None:
                    return
                try:
                    result = await asyncio.to_thread(service.stop)
                    if result is False:
                        raise TimeoutError(f"{name} did not stop before its timeout")
                    worker_thread = getattr(service, "_thread", None)
                    if worker_thread is not None and worker_thread.is_alive():
                        raise TimeoutError(f"{name} thread is still alive after stop")
                except Exception as exc:
                    unconfirmed.add(failure_status)
                    message = f"shutdown: {type(exc).__name__}: {exc}"
                    self._shutdown_errors[failure_status] = message
                    self.state.set_component(failure_status, "error", message)
                    logger.exception("%s shutdown failed", name)

            await stop_service("ML worker", self.ml_worker, "ml")
            await stop_service("camera reader", self.reader, "camera")

            if self.gps_service is not None:
                try:
                    await self.gps_service.stop()
                    self.state.set_gps_connection(False, enabled=self.enable_gps)
                except Exception as exc:
                    unconfirmed.add("gps")
                    message = f"shutdown: {type(exc).__name__}: {exc}"
                    self._shutdown_errors["gps"] = message
                    self.state.set_component("gps", "error", message)
                    logger.exception("GPS receiver shutdown failed")

            for name, worker, timeout, component in (
                ("camera processor", self._camera_thread, 3.0, "camera"),
                ("ML monitor", self._ml_monitor_thread, 1.0, "ml"),
            ):
                if worker is None:
                    continue
                try:
                    await asyncio.to_thread(worker.join, timeout)
                    if worker.is_alive():
                        raise TimeoutError(f"{name} thread is still alive after {timeout:g}s")
                except Exception as exc:
                    unconfirmed.add(component)
                    message = f"shutdown: {type(exc).__name__}: {exc}"
                    self._shutdown_errors[component] = message
                    self.state.set_component(component, "error", message)
                    logger.exception("%s shutdown failed", name)

            if self._imu_stop is not None:
                self._imu_stop.set()
            if self._imu_task is not None:
                try:
                    if self._imu_task.cancelled():
                        raise asyncio.CancelledError
                    await asyncio.wait_for(
                        asyncio.shield(self._imu_task),
                        timeout=self.imu_shutdown_timeout_seconds,
                    )
                except asyncio.TimeoutError:
                    if self._imu_task.done() and not self._imu_task.cancelled():
                        task_error = self._imu_task.exception()
                        if task_error is None:
                            task_error = RuntimeError("IMU receiver task ended unexpectedly")
                        message = f"shutdown: {type(task_error).__name__}: {task_error}"
                        logger.error("IMU receiver shutdown failed: %s", message)
                    else:
                        message = f"shutdown: TimeoutError: IMU receiver did not stop within " \
                            f"{self.imu_shutdown_timeout_seconds:g}s"
                        logger.error(message)
                    unconfirmed.add("imu")
                    self._shutdown_errors["imu"] = message
                    self.state.set_component("imu", "error", message)
                except Exception as exc:
                    unconfirmed.add("imu")
                    message = f"shutdown: {type(exc).__name__}: {exc}"
                    self._shutdown_errors["imu"] = message
                    self.state.set_component("imu", "error", message)
                    logger.exception("IMU receiver shutdown failed")
                except asyncio.CancelledError:
                    # Do not swallow cancellation of the runtime's shutdown caller.
                    if asyncio.current_task() and asyncio.current_task().cancelling():
                        raise
                    unconfirmed.add("imu")
                    message = "shutdown: CancelledError: IMU receiver task was cancelled unexpectedly"
                    self._shutdown_errors["imu"] = message
                    self.state.set_component("imu", "error", message)
                    logger.error(message)

            current = self.state.get_system_snapshot()["components"]
            for name in ("imu", "gps", "camera", "aruco", "pose", "ml"):
                component = current.get(name, {})
                if name not in unconfirmed and name in self._shutdown_errors:
                    self._shutdown_errors.pop(name, None)
                    self.state.set_component(name, "stopped", error=None)
                    continue
                if component.get("status") not in ("disabled", "error"):
                    self.state.set_component(name, "stopped", component.get("error"))

            if unconfirmed:
                self.state.set_system_status("shutdown_failed")
                # Keep _started set so a caller can safely retry shutdown.
                logger.error("SUPRA shutdown incomplete for: %s", ", ".join(sorted(unconfirmed)))
            else:
                self.state.set_system_status("stopped")
                self._started = False
                logger.info("SUPRA runtime stopped")

    def get_system_snapshot(self) -> dict[str, Any]:
        if self.imu_service is not None:
            self.state.update_imu(self.imu_service.get_snapshot(), enabled=self.enable_imu)
        if self.ml_worker is not None and "ml" not in self._shutdown_errors:
            try:
                status = self.ml_worker.get_status()
                self.state.update_ml(status.get("latest_result"), status.get("last_error"),
                                     enabled=True, running=status.get("running", False),
                                     model_type=self._ml_model_type,
                                     model_status="ready" if status.get("running") else "error",
                                     model_path=self._ml_model_path)
            except Exception as exc:
                self.state.update_ml(None, f"{type(exc).__name__}: {exc}", enabled=True,
                                     model_type=self._ml_model_type, model_status="error",
                                     model_path=self._ml_model_path)
        return self.state.get_system_snapshot()

    def get_gps_snapshot(self) -> dict[str, Any]:
        return self.state.get_gps_snapshot()

    def get_imu_snapshot(self) -> dict[str, Any]:
        if self.imu_service is None:
            return {"enabled": self.enable_imu, "connected": False, "fresh": False,
                    "last_packet_age_ms": None, "telemetry": None}
        return {"enabled": self.enable_imu, **self.imu_service.get_snapshot()}

    def get_camera_status(self) -> dict[str, Any]:
        return self.get_system_snapshot()["camera"]

    def get_latest_detections(self) -> dict[str, Any]:
        return self.get_system_snapshot()["aruco"]

    def get_latest_pose(self) -> dict[str, Any]:
        return self.get_system_snapshot()["pose"]

    def get_latest_ml_result(self) -> dict[str, Any]:
        return self.get_system_snapshot()["ml"]

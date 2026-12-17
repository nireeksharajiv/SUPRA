"""Thread-safe vision pipeline service wrapping SUPRA stream, ArUco, pose, and ML modules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from backend.schemas import (
    DetectionSummarySnapshot,
    MarkerDetectionItem,
    MarkerPoseItem,
    MlStatusSnapshot,
    PipelineConfigSnapshot,
    PipelineStartRequest,
    PipelineStatusResponse,
    PoseSummarySnapshot,
    StreamMetricsSnapshot,
)

logger = logging.getLogger("supra.backend.pipeline")

PREVIEW_REFRESH_S = 1.0  # how often the preview is redrawn while no new frames arrive

_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "auth",
        "authorization",
        "credential",
        "credentials",
        "username",
        "user",
        "key",
    }
)


class PipelineError(Exception):
    """Domain error carrying an HTTP status code for API handlers."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class _ValidatedStreamConfig:
    raw_url: str
    sanitized_url: str
    connect_timeout_s: float
    read_timeout_s: float
    reconnect_delay_s: float
    max_reconnect_delay_s: float
    username: Optional[str]
    password: Optional[str]


def _sanitize_url(raw_url: str) -> Tuple[Optional[str], Optional[str]]:
    cleaned = raw_url.strip()
    if not cleaned:
        return None, "stream_url is empty."
    try:
        parts = urlsplit(cleaned)
        port = parts.port
    except ValueError:
        return None, "stream_url is malformed."

    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None, "stream_url must use http:// or https:// with a valid host."

    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host

    sanitized_query = parts.query
    if parts.query:
        safe_pairs = [
            (k, "***" if k.lower() in _SENSITIVE_KEYS else v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
        ]
        sanitized_query = urlencode(safe_pairs)

    return urlunsplit((parts.scheme, netloc, parts.path, sanitized_query, "")), None


def _positive_finite_float(value: Any, default: float, field_name: str) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise PipelineError(400, f"Invalid numeric setting for reader.{field_name}.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise PipelineError(400, f"Invalid numeric setting for reader.{field_name}.") from exc
    if not math.isfinite(num) or num <= 0:
        raise PipelineError(400, f"reader.{field_name} must be a positive finite number.")
    return num


def _optional_str(value: Any, field_name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise PipelineError(400, f"reader.{field_name} must be a string or null.")
    return value


def _format_rel_path(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


class VisionPipelineService:
    """Inert-on-init orchestrator for live MJPEG, ArUco, camera-relative pose, and ML."""

    def __init__(
        self,
        *,
        repo_root: Path,
        runtime_data_dir: Optional[Path] = None,
        stream_config_path: Path,
        calibration_results_dir: Path,
        reader_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._repo_root = Path(repo_root)
        self._runtime_data_dir = (
            Path(runtime_data_dir) if runtime_data_dir is not None else self._repo_root / "data"
        )
        self._stream_config_path = Path(stream_config_path)
        self._calibration_results_dir = Path(calibration_results_dir)
        self._reader_factory = reader_factory

        self._lifecycle_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._stop_event = threading.Event()

        self._state: str = "idle"
        self._started_at_utc: Optional[str] = None
        self._last_error: Optional[str] = None

        self._reader: Any = None
        self._detector: Any = None
        self._pose_estimator: Any = None
        self._pose_logger: Any = None
        self._ml_worker: Any = None
        self._stats: Any = None
        self._worker_thread: Optional[threading.Thread] = None

        self._config_snapshot: Optional[PipelineConfigSnapshot] = None
        self._calibration_run_id: Optional[str] = None
        self._ml_mode: str = "none"
        self._ml_available: bool = False
        self._ml_model_trained: bool = False
        self._ml_experimental: bool = False
        self._ml_unavailable_reason: Optional[str] = None
        self._ml_interval_s: float = 1.0

        self._raw_jpeg: Optional[bytes] = None
        self._annotated_jpeg: Optional[bytes] = None
        self._latest_seq: int = 0
        self._preview_rev: int = 0  # grows with every new preview image, also for an old frame
        self._readings_mono: Optional[float] = None  # when the current readings were taken
        self._current_detections: List[MarkerDetectionItem] = []
        self._current_poses: List[MarkerPoseItem] = []

    @property
    def is_running(self) -> bool:
        with self._frame_cond:
            return self._state == "running"

    def set_stream_config_path(self, path: Path) -> None:
        """Update config path only while idle (helper for testing)."""
        with self._lifecycle_lock:
            if self._state != "idle":
                raise PipelineError(409, "Cannot change configuration path while pipeline is active.")
            self._stream_config_path = Path(path)

    def _load_stream_config(
        self,
        stream_config_path: Optional[Path] = None,
    ) -> _ValidatedStreamConfig:
        path = Path(stream_config_path) if stream_config_path is not None else self._stream_config_path
        environment_url = os.environ.get("SUPRA_STREAM_URL", "").strip()
        if environment_url:
            data = {
                "stream_url": environment_url,
                "reader": {
                    "username": os.environ.get("SUPRA_STREAM_USERNAME") or None,
                    "password": os.environ.get("SUPRA_STREAM_PASSWORD") or None,
                },
            }
        else:
            if not path.is_file():
                raise PipelineError(400, "Stream configuration file not found.")
            try:
                if path.stat().st_size == 0:
                    raise PipelineError(400, "Stream configuration file is empty.")
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except PipelineError:
                raise
            except (OSError, ValueError) as exc:
                raise PipelineError(400, "Stream configuration is not valid JSON.") from exc

        if not isinstance(data, dict):
            raise PipelineError(400, "Stream configuration root must be a JSON object.")

        raw_url = data.get("stream_url")
        if raw_url is None:
            raise PipelineError(400, "Stream configuration is missing 'stream_url'.")
        if not isinstance(raw_url, str):
            raise PipelineError(400, "Stream configuration 'stream_url' must be a string.")

        sanitized_url, url_err = _sanitize_url(raw_url)
        if url_err is not None or sanitized_url is None:
            raise PipelineError(400, url_err or "Invalid stream_url.")
        if "phone_ip" in sanitized_url.lower():
            raise PipelineError(400, "Stream URL still contains placeholder 'PHONE_IP'.")

        raw_reader = data.get("reader")
        if raw_reader is None:
            raw_reader = {}
        elif not isinstance(raw_reader, dict):
            raise PipelineError(400, "Stream configuration 'reader' section must be a JSON object.")

        connect_timeout_s = _positive_finite_float(
            raw_reader.get("connect_timeout_s"), 5.0, "connect_timeout_s"
        )
        read_timeout_s = _positive_finite_float(
            raw_reader.get("read_timeout_s"), 3.0, "read_timeout_s"
        )
        reconnect_delay_s = _positive_finite_float(
            raw_reader.get("reconnect_delay_s"), 1.0, "reconnect_delay_s"
        )
        max_reconnect_delay_s = _positive_finite_float(
            raw_reader.get("max_reconnect_delay_s"), 10.0, "max_reconnect_delay_s"
        )
        username = _optional_str(raw_reader.get("username"), "username")
        password = _optional_str(raw_reader.get("password"), "password")

        return _ValidatedStreamConfig(
            raw_url=raw_url.strip(),
            sanitized_url=sanitized_url,
            connect_timeout_s=connect_timeout_s,
            read_timeout_s=read_timeout_s,
            reconnect_delay_s=reconnect_delay_s,
            max_reconnect_delay_s=max_reconnect_delay_s,
            username=username,
            password=password,
        )

    def _resolve_calibration_file(
        self,
        calibration_run_id: Optional[str],
        calibration_path: Optional[str],
        *,
        calibration_results_dir: Optional[Path] = None,
    ) -> Tuple[Optional[Path], Optional[str]]:
        if calibration_run_id is None and calibration_path is None:
            return None, None

        base_dir = (
            Path(calibration_results_dir)
            if calibration_results_dir is not None
            else self._calibration_results_dir
        ).resolve()

        resolved_from_id: Optional[Path] = None
        if calibration_run_id is not None:
            run_id = calibration_run_id.strip()
            if (
                not run_id
                or "\x00" in run_id
                or "/" in run_id
                or "\\" in run_id
                or run_id in (".", "..")
            ):
                raise PipelineError(400, "Invalid calibration_run_id.")
            candidate = (base_dir / run_id / "camera_intrinsics.json").resolve()
            if not candidate.is_relative_to(base_dir) or candidate.parent.parent != base_dir:
                raise PipelineError(400, "calibration_run_id escapes calibration results directory.")
            resolved_from_id = candidate

        resolved_from_path: Optional[Path] = None
        if calibration_path is not None:
            rel = calibration_path.strip()
            if not rel or "\x00" in rel:
                raise PipelineError(400, "Invalid calibration_path.")
            raw_p = Path(rel)
            if raw_p.is_absolute() or raw_p.drive:
                raise PipelineError(400, "calibration_path must be relative to calibration results directory.")
            candidate = (base_dir / raw_p).resolve()
            if not candidate.is_relative_to(base_dir) or candidate == base_dir:
                raise PipelineError(400, "calibration_path escapes calibration results directory.")
            if candidate.is_dir():
                candidate = (candidate / "camera_intrinsics.json").resolve()
                if not candidate.is_relative_to(base_dir):
                    raise PipelineError(400, "calibration_path escapes calibration results directory.")
            resolved_from_path = candidate

        if not base_dir.is_dir():
            raise PipelineError(400, "Calibration results directory does not exist.")

        if (
            resolved_from_id is not None
            and resolved_from_path is not None
            and resolved_from_id != resolved_from_path
        ):
            raise PipelineError(422, "calibration_run_id and calibration_path refer to different files.")

        target = resolved_from_id or resolved_from_path
        assert target is not None
        if not target.is_file():
            raise PipelineError(400, f"Calibration intrinsics file not found: {_format_rel_path(target, base_dir)}")

        run_id = calibration_run_id.strip() if calibration_run_id is not None else target.parent.name
        return target, run_id

    def _init_ml_worker(
        self,
        reader: Any,
        req: PipelineStartRequest,
    ) -> Tuple[Any, bool, bool, bool, Optional[str]]:
        if req.ml_mode == "none":
            return None, False, False, False, None

        try:
            from ml.video_worker import SUPRAVideoWorker

            if req.ml_mode == "binary":
                from ml.inference import (
                    SOLNET_BINARY_CONFIDENCE_THRESHOLD,
                    SolNetBinaryClassifier,
                )

                threshold = (
                    req.ml_threshold
                    if req.ml_threshold is not None
                    else SOLNET_BINARY_CONFIDENCE_THRESHOLD
                )
                classifier = SolNetBinaryClassifier(confidence_threshold=threshold)
                classifier.warmup()
                worker = SUPRAVideoWorker(
                    reader,
                    classifier=classifier,
                    inference_interval=req.ml_interval_s,
                )
                return worker, True, True, True, None

            from ml.inference import SUPRAClassifier

            allow_untrained = req.ml_mode == "demo"
            classifier = SUPRAClassifier(allow_untrained=allow_untrained)
            worker = SUPRAVideoWorker(
                reader,
                classifier=classifier,
                inference_interval=req.ml_interval_s,
            )
            return worker, True, bool(classifier.is_trained), False, None
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("ML initialization disabled (%s mode): %s", req.ml_mode, reason)
            return None, False, False, req.ml_mode == "binary", reason

    def start(
        self,
        req: Optional[PipelineStartRequest] = None,
        *,
        stream_config_path: Optional[Path] = None,
        calibration_results_dir: Optional[Path] = None,
    ) -> PipelineStatusResponse:
        """Validate configuration and start stream, ArUco, optional pose, and optional ML."""
        request = req or PipelineStartRequest()
        with self._lifecycle_lock:
            if self._state in ("starting", "running", "stopping"):
                raise PipelineError(409, f"Vision pipeline is already {self._state}.")

            self._state = "starting"
            self._last_error = None
            stream_cfg = None
            reader = None
            ml_worker = None
            pose_logger = None
            worker_thread = None

            effective_calib_dir = (
                Path(calibration_results_dir)
                if calibration_results_dir is not None
                else self._calibration_results_dir
            )

            try:
                stream_cfg = self._load_stream_config(stream_config_path)

                from src.markers.aruco_detector import ArucoMarkerDetector
                from src.markers.aruco_pose import (
                    ArucoPoseEstimator,
                    CalibrationError,
                    CameraModel,
                    ProvisionalCalibrationError,
                )
                from src.video.stream_reader import StreamReader
                from tools.aruco_live import (
                    LiveStats,
                    PoseCsvLogger,
                    accepted_marker_ids,
                    default_pose_csv_path,
                )

                try:
                    marker_ids = accepted_marker_ids(request.ids)
                    if request.ids is not None and set(request.ids) - set(marker_ids):
                        logger.warning(
                            "Ignoring marker IDs %s: not SUPRA markers.",
                            sorted(set(request.ids) - set(marker_ids)),
                        )
                    detector = ArucoMarkerDetector(
                        dictionary=request.dictionary,
                        allowed_ids=marker_ids,
                    )
                except (ValueError, RuntimeError) as exc:
                    raise PipelineError(400, f"Invalid ArUco detector configuration: {exc}") from exc

                calib_file, calib_run_id = self._resolve_calibration_file(
                    request.calibration_run_id,
                    request.calibration_path,
                    calibration_results_dir=effective_calib_dir,
                )

                pose_estimator = None
                if calib_file is not None:
                    try:
                        camera = CameraModel.from_intrinsics_file(
                            str(calib_file),
                            allow_provisional=request.allow_provisional,
                        )
                        pose_estimator = ArucoPoseEstimator(
                            camera,
                            marker_size_m=request.marker_size_m,
                        )
                    except ProvisionalCalibrationError as exc:
                        raise PipelineError(400, str(exc)) from exc
                    except (CalibrationError, ValueError, RuntimeError) as exc:
                        raise PipelineError(400, f"Cannot load calibration: {exc}") from exc

                if self._reader_factory is not None:
                    reader = self._reader_factory(
                        stream_cfg.raw_url,
                        connect_timeout=stream_cfg.connect_timeout_s,
                        read_timeout=stream_cfg.read_timeout_s,
                        reconnect_delay=stream_cfg.reconnect_delay_s,
                        max_reconnect_delay=stream_cfg.max_reconnect_delay_s,
                        username=stream_cfg.username,
                        password=stream_cfg.password,
                    )
                else:
                    reader = StreamReader(
                        stream_cfg.raw_url,
                        connect_timeout=stream_cfg.connect_timeout_s,
                        read_timeout=stream_cfg.read_timeout_s,
                        reconnect_delay=stream_cfg.reconnect_delay_s,
                        max_reconnect_delay=stream_cfg.max_reconnect_delay_s,
                        username=stream_cfg.username,
                        password=stream_cfg.password,
                    )

                ml_worker, ml_avail, ml_trained, ml_exp, ml_reason = self._init_ml_worker(
                    reader,
                    request,
                )

                pose_csv_rel: Optional[str] = None
                if request.record_pose_csv and pose_estimator is not None:
                    log_dir = self._runtime_data_dir / "logs" / "pose"
                    csv_path = default_pose_csv_path(log_dir=str(log_dir))
                    pose_logger = PoseCsvLogger(csv_path)
                    pose_csv_rel = _format_rel_path(Path(pose_logger.path), self._repo_root)

                stats = LiveStats()
                self._stop_event.clear()

                with self._frame_cond:
                    self._raw_jpeg = None
                    self._annotated_jpeg = None
                    self._latest_seq = 0
                    self._preview_rev = 0
                    self._readings_mono = None
                    self._current_detections = []
                    self._current_poses = []

                self._reader = reader
                self._detector = detector
                self._pose_estimator = pose_estimator
                self._pose_logger = pose_logger
                self._ml_worker = ml_worker
                self._stats = stats
                self._calibration_run_id = calib_run_id
                self._ml_mode = request.ml_mode
                self._ml_available = ml_avail
                self._ml_model_trained = ml_trained
                self._ml_experimental = ml_exp
                self._ml_unavailable_reason = ml_reason
                self._ml_interval_s = request.ml_interval_s
                self._started_at_utc = datetime.now(timezone.utc).isoformat()
                self._config_snapshot = PipelineConfigSnapshot(
                    stream_url=stream_cfg.sanitized_url,
                    dictionary=request.dictionary,
                    allowed_ids=marker_ids,
                    marker_size_m=request.marker_size_m,
                    preview_width=request.preview_width,
                    calibration_run_id=calib_run_id,
                    calibration_path=(
                        _format_rel_path(calib_file, effective_calib_dir)
                        if calib_file is not None
                        else None
                    ),
                    allow_provisional=request.allow_provisional,
                    ml_mode=request.ml_mode,
                    ml_interval_s=request.ml_interval_s,
                    ml_threshold=request.ml_threshold,
                    record_pose_csv=request.record_pose_csv,
                    pose_csv_path=pose_csv_rel,
                )

                reader.start()
                if ml_worker is not None:
                    ml_worker.start()

                worker_thread = threading.Thread(
                    target=self._run_loop,
                    name="SUPRA-Vision-Pipeline",
                    daemon=True,
                )
                self._worker_thread = worker_thread
                with self._frame_cond:
                    self._state = "running"
                worker_thread.start()
            except Exception as exc:
                self._cleanup_after_failure(
                    reader=reader,
                    ml_worker=ml_worker,
                    pose_logger=pose_logger,
                    worker_thread=worker_thread,
                    error_detail=exc.detail if isinstance(exc, PipelineError) else str(exc),
                )
                raise

            return self._build_status_locked()

    def _cleanup_after_failure(
        self,
        *,
        reader: Any,
        ml_worker: Any,
        pose_logger: Any,
        worker_thread: Optional[threading.Thread],
        error_detail: str,
    ) -> None:
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        try:
            if ml_worker is not None:
                try:
                    ml_worker.stop(timeout=5.0)
                except Exception:
                    logger.exception("Failed stopping ML worker during startup rollback.")
        finally:
            try:
                if worker_thread is not None and worker_thread.is_alive():
                    worker_thread.join(timeout=5.0)
            finally:
                try:
                    if pose_logger is not None:
                        pose_logger.close()
                finally:
                    if reader is not None:
                        try:
                            reader.stop()
                        except Exception:
                            logger.exception("Failed stopping StreamReader during startup rollback.")

        self._reader = None
        self._detector = None
        self._pose_estimator = None
        self._pose_logger = None
        self._ml_worker = None
        self._worker_thread = None
        with self._frame_cond:
            self._state = "idle"
            self._last_error = error_detail
            self._frame_cond.notify_all()

    def stop(self) -> PipelineStatusResponse:
        """Idempotently stop ML worker, processing thread, pose CSV logger, and StreamReader."""
        with self._lifecycle_lock:
            if self._state == "idle":
                return self._build_status_locked()

            self._state = "stopping"
            self._stop_event.set()
            with self._frame_cond:
                self._frame_cond.notify_all()

            ml_worker = self._ml_worker
            worker_thread = self._worker_thread
            pose_logger = self._pose_logger
            reader = self._reader

            try:
                if ml_worker is not None:
                    try:
                        ml_worker.stop(timeout=5.0)
                    except Exception:
                        logger.exception("Error while stopping ML worker.")
            finally:
                try:
                    if worker_thread is not None and worker_thread.is_alive():
                        worker_thread.join(timeout=5.0)
                finally:
                    try:
                        if pose_logger is not None:
                            pose_logger.close()
                    finally:
                        if reader is not None:
                            try:
                                reader.stop()
                            except Exception:
                                logger.exception("Error while stopping StreamReader.")

            final_status = self._build_status_locked(final_state="idle")
            with self._frame_cond:
                self._ml_worker = None
                self._worker_thread = None
                self._pose_logger = None
                self._reader = None
                self._detector = None
                self._pose_estimator = None
                self._state = "idle"
                self._frame_cond.notify_all()

            return final_status

    def _run_loop(self) -> None:
        import cv2
        from src.markers.aruco_detector import draw_detections
        from src.markers.aruco_pose import ImageSizeMismatchError
        from tools.aruco_live import (
            draw_overlay,
            draw_poses,
            estimate_frame_poses,
            is_fresh,
            ml_binary_overlay,
            overlay_lines,
            process_packet,
        )

        reader = self._reader
        detector = self._detector
        pose_estimator = self._pose_estimator
        pose_logger = self._pose_logger
        ml_worker = self._ml_worker
        stats = self._stats
        preview_width = self._config_snapshot.preview_width if self._config_snapshot else 960

        last_seq = 0
        last_packet = None
        last_image = None
        last_frame_mono = None
        refreshed_mono = None

        def render_preview(drawn: Any, packet: Any) -> bytes:
            """Resize, add the text overlay and encode one preview image."""
            h, w = drawn.shape[:2]
            if preview_width and w > preview_width:
                drawn = cv2.resize(
                    drawn,
                    (preview_width, max(1, int(round(h * preview_width / w)))),
                    interpolation=cv2.INTER_AREA,
                )

            now_mono = time.perf_counter()
            age_s = max(0.0, time.time() - packet.arrival_time)
            reader_state = getattr(reader, "state", "CONNECTED")
            arrival_hist = reader.arrival_history() if hasattr(reader, "arrival_history") else []
            with self._stats_lock:
                rec_fps = stats.received_fps(arrival_hist)
                lines = overlay_lines(
                    stats,
                    reader_state,
                    rec_fps,
                    age_s,
                    now_mono,
                    camera=pose_estimator.camera if pose_estimator is not None else None,
                )

            if ml_worker is not None:
                ml_status = ml_worker.get_status()
                ml_res = ml_status.get("latest_result")
                ml_err = ml_status.get("last_error")
                if ml_res is not None and ml_res["prediction"].get("model_type") == "solnet_binary":
                    ml_text, ml_colour = ml_binary_overlay(
                        ml_res,
                        packet.seq,
                        getattr(ml_worker, "inference_interval", self._ml_interval_s),
                    )
                    if ml_err:
                        ml_text += f" | last error: {ml_err[:40]}"
                    lines.append((ml_text, ml_colour))
                elif ml_res is not None:
                    pred = ml_res["prediction"]
                    pred_status = pred.get("status")
                    if pred_status == "untrained_demo":
                        lines.append(
                            (
                                f"ML DEMO - UNTRAINED | frame {ml_res['frame_seq']} | "
                                f"{pred['inference_time_ms']:.1f} ms",
                                (0, 200, 255),
                            )
                        )
                    elif pred_status == "classified":
                        lines.append(
                            (
                                f"ML: {pred['predicted_class']} {pred['confidence']:.1f}% | "
                                f"frame {ml_res['frame_seq']} | {pred['inference_time_ms']:.1f} ms",
                                (0, 255, 0),
                            )
                        )
                    else:
                        lines.append(
                            (
                                f"ML: UNCERTAIN | frame {ml_res['frame_seq']} | "
                                f"{pred['confidence']:.1f}%",
                                (0, 200, 255),
                            )
                        )
                elif ml_err:
                    lines.append((f"ML ERROR: {ml_err[:80]}", (0, 0, 255)))
                else:
                    lines.append(("ML: waiting for first inference...", (0, 255, 255)))
            elif self._ml_unavailable_reason:
                lines.append((f"ML UNAVAILABLE: {self._ml_unavailable_reason[:80]}", (0, 0, 255)))

            if drawn.shape[0] >= 24 and drawn.shape[1] >= 40:
                draw_overlay(drawn, lines, cv2)

            ok, encoded = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return encoded.tobytes() if ok else packet.jpeg

        while not self._stop_event.is_set():
            # No usable frame for a while: redraw the last picture without markers, and keep
            # redrawing it, so the preview never shows an old pose as a current one.
            now = time.perf_counter()
            if (
                last_image is not None
                and not is_fresh(last_frame_mono, now)
                and (refreshed_mono is None or now - refreshed_mono >= PREVIEW_REFRESH_S)
            ):
                refreshed_mono = now
                try:
                    preview = render_preview(last_image.copy(), last_packet)
                    with self._frame_cond:
                        self._annotated_jpeg = preview
                        self._preview_rev += 1
                        self._frame_cond.notify_all()
                except Exception:
                    logger.exception("Could not refresh the preview of an old frame.")

            t_wait_start = time.perf_counter()
            try:
                packet = reader.get_latest(newer_than=last_seq, timeout=0.05)
            except Exception as exc:
                logger.exception("StreamReader.get_latest failed: %s", exc)
                with self._frame_cond:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                self._stop_event.wait(0.05)
                continue

            if packet is None:
                # Guard against non-blocking fake readers in tests spinning CPU.
                if (time.perf_counter() - t_wait_start) < 0.01:
                    self._stop_event.wait(0.02)
                continue

            last_seq = packet.seq
            received_mono = time.perf_counter()

            try:
                image, result = process_packet(packet, detector)
            except Exception as exc:
                logger.exception("Frame decode/detection error on seq %s: %s", packet.seq, exc)
                with self._frame_cond:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                continue

            if image is None or result is None:
                with self._stats_lock:
                    stats.record_decode_failure(packet.seq)
                continue

            with self._stats_lock:
                stats.update(packet.seq, result)

            poses = []
            if pose_estimator is not None:
                try:
                    poses, pose_ms = estimate_frame_poses(pose_estimator, result)
                    with self._stats_lock:
                        stats.record_poses(poses, pose_ms)
                    if pose_logger is not None:
                        pose_logger.log_frame(
                            packet.seq,
                            poses,
                            pose_ms,
                            pose_estimator.camera.accepted,
                            packet.arrival_time,
                        )
                except ImageSizeMismatchError as exc:
                    with self._stats_lock:
                        stats.record_pose_size_mismatch(exc)
                    if pose_logger is not None:
                        pose_logger.log_size_mismatch(
                            packet.seq,
                            result,
                            pose_estimator.camera.accepted,
                            packet.arrival_time,
                        )
                except Exception as exc:
                    logger.exception("Pose estimation error on seq %s: %s", packet.seq, exc)
                    with self._frame_cond:
                        self._last_error = f"{type(exc).__name__}: {exc}"

            last_packet, last_image = packet, image
            last_frame_mono, refreshed_mono = received_mono, None
            drawn = draw_detections(image, result, copy=True)
            if poses and pose_estimator is not None:
                draw_poses(drawn, poses, pose_estimator.camera, cv2)

            annotated_bytes = render_preview(drawn, packet)

            det_items = [
                MarkerDetectionItem(
                    marker_id=m.marker_id,
                    corners_px=[[float(pt[0]), float(pt[1])] for pt in m.corners],
                    center_px=[float(m.center[0]), float(m.center[1])],
                    mean_side_px=round(float(m.mean_side_px), 2),
                    area_px=round(float(m.area_px), 2),
                )
                for m in result.markers
            ]
            pose_items = [
                MarkerPoseItem(
                    marker_id=p.marker_id,
                    status=p.status,
                    valid=p.valid,
                    calibration_accepted=p.calibration_accepted,
                    provisional=not p.calibration_accepted,
                    marker_size_m=p.marker_size_m,
                    tvec_m=[float(v) for v in p.tvec_m] if p.tvec_m is not None else None,
                    rvec=[float(v) for v in p.rvec] if p.rvec is not None else None,
                    distance_m=float(p.distance_m) if p.distance_m is not None else None,
                    tilt_deg=float(p.tilt_deg) if p.tilt_deg is not None else None,
                    reprojection_rms_px=(
                        float(p.reprojection_rms_px)
                        if p.reprojection_rms_px is not None
                        else None
                    ),
                    reprojection_max_px=(
                        float(p.reprojection_max_px)
                        if p.reprojection_max_px is not None
                        else None
                    ),
                    ambiguity_ratio=(
                        float(p.ambiguity_ratio)
                        if p.ambiguity_ratio is not None and math.isfinite(p.ambiguity_ratio)
                        else None
                    ),
                    detail=p.detail,
                )
                for p in poses
            ]

            with self._frame_cond:
                self._raw_jpeg = packet.jpeg
                self._annotated_jpeg = annotated_bytes
                self._latest_seq = packet.seq
                self._preview_rev += 1
                self._readings_mono = received_mono
                self._current_detections = det_items
                self._current_poses = pose_items
                self._frame_cond.notify_all()

    def get_snapshot(self, *, annotated: bool = True) -> Tuple[bytes, int]:
        """Return latest cached raw or annotated JPEG bytes and sequence number."""
        with self._frame_cond:
            if self._state != "running":
                raise PipelineError(409, "Vision pipeline is not running.")
            jpeg = self._annotated_jpeg if annotated else self._raw_jpeg
            seq = self._latest_seq
        if jpeg is None:
            raise PipelineError(503, "No usable video frame available yet.")
        return jpeg, seq

    def capture_inspection(self) -> Dict[str, Any]:
        """Return the current raw frame with the markers, pose and model result of that same frame.

        The live worker's result may belong to an earlier frame, so its already loaded
        classifier is run once more on exactly the frame that is returned."""
        from src.video.stream_reader import decode_jpeg
        from tools.aruco_live import is_fresh

        with self._frame_cond:
            if self._state != "running":
                raise PipelineError(409, "Start a session before saving an inspection.")
            jpeg = self._raw_jpeg
            seq = self._latest_seq
            fresh = self._readings_mono is not None and is_fresh(
                self._readings_mono, time.perf_counter()
            )
            detections = list(self._current_detections)
            poses = list(self._current_poses)
            worker = self._ml_worker
            ml_mode = self._ml_mode
            ml_trained = self._ml_model_trained
            ml_reason = self._ml_unavailable_reason
        if jpeg is None or not fresh:
            raise PipelineError(503, "No live camera picture. Check the camera, then try again.")

        prediction: Optional[Dict[str, Any]] = None
        ml_error: Optional[str] = None
        model_path: Optional[str] = None
        model_sha256: Optional[str] = None
        classifier = getattr(worker, "classifier", None)
        # An untrained demo model must never produce a stored inspection result.
        if classifier is not None and ml_trained and ml_mode in ("binary", "3class"):
            info = getattr(classifier, "checkpoint_info", None) or {}
            path = info.get("path") or getattr(classifier, "model_path", None)
            model_path = str(path) if path else None
            model_sha256 = info.get("sha256")
            try:
                frame = decode_jpeg(jpeg)
                if frame is None:
                    raise ValueError(f"Could not decode frame {seq}")
                prediction = classifier.classify_frame(frame)
            except Exception as exc:
                logger.exception("Inspection classification failed on frame %s", seq)
                ml_error = f"{type(exc).__name__}: {exc}"
        return {
            "jpeg": jpeg,
            "frame_seq": seq,
            "detections": detections,
            "poses": poses,
            "ml_mode": ml_mode,
            "prediction": prediction,
            "ml_error": ml_error,
            "ml_unavailable_reason": ml_reason,
            "model_path": model_path,
            "model_sha256": model_sha256,
        }

    def wait_for_frame(
        self,
        last_rev: int,
        *,
        annotated: bool = True,
        timeout: float = 0.25,
    ) -> Optional[Tuple[bytes, int]]:
        """Wait up to timeout for a preview newer than last_rev; None if timed out or stopped.

        Returns the JPEG and its preview revision, which the caller passes back next time."""
        deadline = time.monotonic() + max(0.01, timeout)
        with self._frame_cond:
            while self._state == "running" and not self._stop_event.is_set():
                jpeg = self._annotated_jpeg if annotated else self._raw_jpeg
                if jpeg is not None and self._preview_rev > last_rev:
                    return jpeg, self._preview_rev
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._frame_cond.wait(remaining)
        return None

    def get_status(self) -> PipelineStatusResponse:
        """Return a thread-safe snapshot of stream, ArUco, pose, and ML status."""
        return self._build_status_locked()

    def _build_status_locked(self, *, final_state: Optional[str] = None) -> PipelineStatusResponse:
        with self._frame_cond:
            state = final_state if final_state is not None else self._state
            has_frame = self._raw_jpeg is not None
            latest_seq = self._latest_seq
            last_error = self._last_error
            started_at = self._started_at_utc
            cfg_snapshot = self._config_snapshot
            # Old readings are withheld, which also clears distance and direction guidance.
            readings_fresh = False
            if self._readings_mono is not None:
                from tools.aruco_live import is_fresh   # already loaded once a frame was processed

                readings_fresh = is_fresh(self._readings_mono, time.perf_counter())
            det_items = list(self._current_detections) if readings_fresh else []
            pose_items = list(self._current_poses) if readings_fresh else []
            reader = self._reader
            pose_estimator = self._pose_estimator
            ml_worker = self._ml_worker
            stats = self._stats
            calib_run_id = self._calibration_run_id
            ml_mode = self._ml_mode
            ml_available = self._ml_available
            ml_model_trained = self._ml_model_trained
            ml_experimental = self._ml_experimental
            ml_unavailable_reason = self._ml_unavailable_reason
            ml_interval_s = self._ml_interval_s

        if reader is not None and hasattr(reader, "stats"):
            rstats = reader.stats()
            arrival_hist = reader.arrival_history() if hasattr(reader, "arrival_history") else []
            with self._stats_lock:
                rec_fps = round(stats.received_fps(arrival_hist), 2) if stats is not None else 0.0
            stream_snap = StreamMetricsSnapshot(
                state=str(rstats.get("state", getattr(reader, "state", "IDLE"))),
                is_connected=bool(getattr(reader, "is_connected", False)),
                received_fps=rec_fps,
                frames_received=int(rstats.get("frames_received", 0)),
                bytes_received=int(rstats.get("bytes_received", 0)),
                connects=int(rstats.get("connects", 0)),
                disconnects=int(rstats.get("disconnects", 0)),
                connect_attempts=int(rstats.get("connect_attempts", 0)),
                bad_frames=int(rstats.get("bad_frames", 0)),
                resyncs=int(rstats.get("resyncs", 0)),
                last_error=rstats.get("last_error"),
            )
        else:
            stream_snap = StreamMetricsSnapshot()

        if stats is not None:
            from tools.aruco_live import is_fresh

            with self._stats_lock:
                summary = stats.summary()
                proc_fps = round(stats.processing_fps(), 2)
                ids_fresh = is_fresh(stats.last_update_mono, time.perf_counter())
                current_ids = list(stats.current_ids) if ids_fresh else []
                frame_size_ok = bool(stats.current_frame_size_ok)
                last_mismatch = str(stats.last_size_mismatch)

            det_snap = DetectionSummarySnapshot(
                frames_processed=int(summary["frames_processed"]),
                frames_skipped=int(summary["frames_skipped_latest_frame_policy"]),
                decode_failures=int(summary["decode_failures"]),
                frames_with_markers=int(summary["frames_with_markers"]),
                frames_without_markers=int(summary["frames_without_markers"]),
                rejected_candidates_total=int(summary["rejected_candidates_total"]),
                processing_fps=proc_fps,
                mean_processing_fps=summary["mean_processing_fps"],
                detect_ms_mean=summary["detect_ms_mean"],
                detect_ms_max=summary["detect_ms_max"],
                last_frame_seq=latest_seq if latest_seq > 0 else None,
                current_ids=current_ids,
                current_detections=det_items,
                per_id=summary["per_id"],
            )
        else:
            summary = {"pose": None}
            frame_size_ok = True
            last_mismatch = ""
            det_snap = DetectionSummarySnapshot()

        if pose_estimator is not None:
            pose_summary = summary.get("pose") or {}
            cam = pose_estimator.camera
            pose_snap = PoseSummarySnapshot(
                enabled=True,
                calibration_run_id=calib_run_id,
                quality_status=cam.quality_status,
                calibration_accepted=cam.accepted,
                provisional=not cam.accepted,
                current_frame_size_ok=frame_size_ok,
                frames_with_pose_attempt=int(pose_summary.get("frames_with_pose_attempt", 0)),
                pose_ms_mean=pose_summary.get("pose_ms_mean"),
                status_counts=pose_summary.get("status_counts", {}),
                frames_refused_size_mismatch=int(
                    pose_summary.get("frames_refused_size_mismatch", 0)
                ),
                last_size_mismatch=last_mismatch,
                current_poses=pose_items,
                per_id=pose_summary.get("per_id", {}),
            )
        else:
            pose_snap = PoseSummarySnapshot(enabled=False)

        if ml_worker is not None:
            ml_status = ml_worker.get_status()
            ml_snap = MlStatusSnapshot(
                mode=ml_mode,  # type: ignore[arg-type]
                enabled=True,
                available=ml_available,
                running=bool(ml_status.get("running", False)),
                model_trained=ml_model_trained,
                experimental=ml_experimental,
                unavailable_reason=ml_unavailable_reason,
                last_frame_seq=int(ml_status.get("last_frame_seq", 0)),
                inferences_completed=int(ml_status.get("inferences_completed", 0)),
                inference_errors=int(ml_status.get("inference_errors", 0)),
                frames_skipped_total=int(ml_status.get("frames_skipped_total", 0)),
                inference_interval_s=float(ml_status.get("inference_interval_s", ml_interval_s)),
                last_error=ml_status.get("last_error"),
                latest_result=ml_status.get("latest_result"),
            )
        else:
            ml_snap = MlStatusSnapshot(
                mode=ml_mode if state == "running" else "none",  # type: ignore[arg-type]
                enabled=(ml_mode != "none" and state == "running"),
                available=False,
                running=False,
                model_trained=False,
                experimental=(ml_mode == "binary" and state == "running"),
                unavailable_reason=ml_unavailable_reason if state == "running" else None,
                inference_interval_s=ml_interval_s,
            )

        return PipelineStatusResponse(
            status=state,  # type: ignore[arg-type]
            running=(state == "running"),
            started_at_utc=started_at,
            has_frame=has_frame,
            last_error=last_error,
            config=cfg_snapshot,
            stream=stream_snap,
            detection=det_snap,
            pose=pose_snap,
            ml=ml_snap,
        )

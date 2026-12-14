"""Validate the live binary SolNet inference path (no training).

Checks, each reported PASS / FAIL / BLOCKED:

  T1  preprocessing parity  - live preprocessing (letterbox + in-memory JPEG q95 4:4:4
                              round-trip) of the ORIGINAL images must equal the processed
                              dataset images pixel for pixel
  T2  offline parity        - live-path predictions vs the stored E2A offline
                              predictions for the same held-out fold
  T3  clean / dirty         - per-class results on the held-out fold (never used for
                              training or early stopping of the selected checkpoint)
  T4  orientation           - portrait vs landscape on the same images
  T5  recorded camera       - replay a recorded IP Webcam MJPEG through the real
                              SUPRAVideoWorker at camera speed (integration/timing only)
  T6  drone footage         - BLOCKED unless --drone-video is given

Inputs are only read. Outputs go to a NEW directory (default
evaluation/solnet_binary/live_inference_validation); baseline, E1, E2A and holdout
directories are refused, and an existing report is never overwritten.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.config import get_paths
from ml.inference import SOLNET_BINARY_LIVE_FOLD, SolNetBinaryClassifier, preprocess_bgr_frame_like_dataset
from ml.video_worker import SUPRAVideoWorker
from src.video.stream_reader import FramePacket

PASS, FAIL, BLOCKED = "PASS", "FAIL", "BLOCKED"
MAX_ABS_PIXEL_DIFF = 0             # live preprocessing must reproduce the dataset image exactly
MIN_LABEL_AGREEMENT = 0.98
MAX_PROB_DIFF_PCT = 5.0


def _protected_dirs() -> list[Path]:
    p = get_paths()
    return [d.resolve() for d in (
        p.solnet_binary_groupkfold_models_dir, p.solnet_binary_e1_groupkfold_models_dir,
        p.solnet_binary_e2a_groupkfold_models_dir, p.solnet_binary_groupkfold_eval_dir,
        p.solnet_binary_e1_groupkfold_eval_dir, p.solnet_binary_e2a_groupkfold_eval_dir,
        p.solnet_binary_holdout_eval_dir, p.solnet_binary_models_dir, p.models_dir,
    )]


def validate_output_dir(output_dir: Path) -> None:
    out = output_dir.resolve()
    for d in _protected_dirs():
        if out == d or d in out.parents:
            raise ValueError(f"Refusing to write validation outputs into protected directory: {out}")


def load_bgr_like_camera(path: Path) -> np.ndarray:
    """Original image -> upright BGR array, as a camera frame would arrive (no EXIF)."""

    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _orientation(w: int, h: int) -> str:
    return "landscape" if w > h else ("portrait" if h > w else "square")


def _metrics(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    dirty = [r for r in rows if r["true_label"] == "dirty"]
    clean = [r for r in rows if r["true_label"] == "clean"]
    tp = sum(r[key] == "dirty" for r in dirty)
    tn = sum(r[key] == "clean" for r in clean)
    fp = len(clean) - tn
    return {
        "n": len(rows),
        "accuracy": round((tp + tn) / len(rows), 4) if rows else None,
        "dirty_n": len(dirty), "dirty_tp": tp,
        "dirty_recall": round(tp / len(dirty), 4) if dirty else None,
        "dirty_precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "clean_n": len(clean), "clean_tn": tn,
        "clean_recall": round(tn / len(clean), 4) if clean else None,
    }


def run_image_tests(classifier: SolNetBinaryClassifier, manifest_csv: Path, offline_pred_csv: Path,
                    eval_sessions: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    offline = {
        str(Path(r["image_path"]).resolve()).lower(): r
        for r in csv.DictReader(offline_pred_csv.open("r", encoding="utf-8-sig"))
    }
    rows: list[dict[str, Any]] = []
    with manifest_csv.open("r", encoding="utf-8-sig") as handle:
        for m in csv.DictReader(handle):
            if m["included_in_processed"] != "True" or m["macro_session_id"] not in eval_sessions:
                continue
            bgr = load_bgr_like_camera(Path(m["image_path"]))
            live_img = np.asarray(preprocess_bgr_frame_like_dataset(bgr), dtype=np.int16)
            with Image.open(m["processed_path"]) as pim:
                processed = np.asarray(pim.convert("RGB"), dtype=np.int16)
            pix = np.abs(live_img - processed)
            pred = classifier.classify_frame(bgr)
            off = offline[str(Path(m["processed_path"]).resolve()).lower()]
            rows.append({
                "image_path": m["image_path"],
                "macro_session_id": m["macro_session_id"],
                "true_label": m["class_label"],
                "orientation": _orientation(int(m["orig_width"]), int(m["orig_height"])),
                "frame_shape": f"{bgr.shape[1]}x{bgr.shape[0]}",
                "preprocess_mean_abs_diff": round(float(pix.mean()), 4),
                "preprocess_max_abs_diff": int(pix.max()),
                "live_label": pred["raw_prediction"],
                "live_status": pred["status"],
                "live_confidence_pct": pred["confidence"],
                "live_dirty_pct": pred["dirty_probability"],
                "offline_label": off["predicted_label"],
                "offline_dirty_pct": round(100.0 * float(off["prob_dirty"]), 2),
                "abs_dirty_pct_diff": round(abs(pred["dirty_probability"] - 100.0 * float(off["prob_dirty"])), 2),
                "preprocess_ms": pred["preprocess_ms"],
                "inference_ms": pred["inference_time_ms"],
            })
    return rows, {"n_images": len(rows)}


class MjpegReplayReader:
    """Minimal StreamReader stand-in: publishes recorded JPEGs at camera speed into a
    single latest-frame slot (same get_latest contract as StreamReader)."""

    def __init__(self, jpegs: list[bytes], fps: float) -> None:
        self._jpegs, self._period = jpegs, 1.0 / fps
        self._cond = threading.Condition()
        self._latest: Optional[FramePacket] = None
        self._stop = threading.Event()
        self.publish_gaps_ms: list[float] = []
        self.published = 0

    def start(self) -> "MjpegReplayReader":
        threading.Thread(target=self._run, name="ReplayReader", daemon=True).start()
        return self

    def _run(self) -> None:
        nxt, prev = time.perf_counter(), None
        for seq, jpeg in enumerate(self._jpegs, start=1):
            if self._stop.is_set():
                break
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            now_m, now_w = time.perf_counter(), time.time()
            with self._cond:
                self._latest = FramePacket(jpeg, seq, now_w, now_m, len(jpeg), 1, 0, seq)
                self._cond.notify_all()
            if prev is not None:
                self.publish_gaps_ms.append((now_m - prev) * 1000)
            prev, self.published = now_m, seq
            nxt += self._period
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    @property
    def done(self) -> bool:
        return self._stop.is_set()

    def get_latest(self, newer_than: int = 0, timeout: Optional[float] = None) -> Optional[FramePacket]:
        with self._cond:
            if timeout:
                end = time.monotonic() + timeout
                while (self._latest is None or self._latest.seq <= newer_than) and not self._stop.is_set():
                    left = end - time.monotonic()
                    if left <= 0:
                        break
                    self._cond.wait(left)
            pkt = self._latest
        return pkt if pkt is not None and pkt.seq > newer_than else None


def read_mjpeg_frames(path: Path, max_frames: int) -> list[bytes]:
    data = path.read_bytes()
    out, pos = [], 0
    while len(out) < max_frames:
        s = data.find(b"\xff\xd8\xff", pos)
        if s == -1:
            break
        e = data.find(b"\xff\xd9", s)
        if e == -1:
            break
        out.append(data[s:e + 2])
        pos = e + 2
    return out


def run_mjpeg_replay(classifier: SolNetBinaryClassifier, mjpeg: Path, seconds: float, fps: float,
                     interval: float) -> dict[str, Any]:
    jpegs = read_mjpeg_frames(mjpeg, int(seconds * fps))
    reader = MjpegReplayReader(jpegs, fps)
    worker = SUPRAVideoWorker(reader, classifier=classifier, inference_interval=interval)
    results: list[dict[str, Any]] = []
    reader.start()
    worker.start()
    last = None
    while not reader.done:
        r = worker.get_latest_result()
        if r is not None and r["frame_seq"] != last:
            last = r["frame_seq"]
            with reader._cond:
                newest_at_read = reader._latest.seq if reader._latest else 0
            results.append({**r, "reader_seq_when_read": newest_at_read})
        time.sleep(0.01)
    worker.stop()
    status = worker.get_status()
    seqs = [r["frame_seq"] for r in results]
    gaps = reader.publish_gaps_ms
    shape = cv2.imdecode(np.frombuffer(jpegs[0], np.uint8), cv2.IMREAD_COLOR).shape if jpegs else None
    return {
        "source": str(mjpeg), "frames_replayed": reader.published, "replay_fps": fps,
        "frame_size": f"{shape[1]}x{shape[0]}" if shape else None,
        "inference_interval_s": interval,
        "inferences": len(results), "inference_errors": status["inference_errors"],
        "frames_skipped_latest_frame_policy": status["frames_skipped_total"],
        "seq_strictly_increasing": all(b > a for a, b in zip(seqs, seqs[1:])),
        "frame_age_at_start_ms_median": round(statistics.median(r["frame_age_at_start_ms"] for r in results), 2) if results else None,
        "frame_age_at_start_ms_max": round(max(r["frame_age_at_start_ms"] for r in results), 2) if results else None,
        "arrival_to_result_ms_median": round(statistics.median(r["arrival_to_result_ms"] for r in results), 2) if results else None,
        "preprocess_ms_median": round(statistics.median(r["prediction"]["preprocess_ms"] for r in results), 2) if results else None,
        "model_inference_ms_median": round(statistics.median(r["model_inference_ms"] for r in results), 2) if results else None,
        "camera_publish_gap_ms_median": round(statistics.median(gaps), 2) if gaps else None,
        "camera_publish_gap_ms_max": round(max(gaps), 2) if gaps else None,
        "expected_gap_ms": round(1000.0 / fps, 2),
        "predictions": dict(sorted({k: sum(r["prediction"]["raw_prediction"] == k for r in results)
                                    for k in ("clean", "dirty")}.items())),
        "note": "Recorded scene contains no solar panels: timing/integration only, not accuracy.",
    }


def main(argv: Optional[list[str]] = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, default=None, help="binary checkpoint (default: live selection)")
    ap.add_argument("--fold", type=int, default=SOLNET_BINARY_LIVE_FOLD,
                    help="E2A fold whose held-out sessions are used (must match the checkpoint)")
    ap.add_argument("--manifest-csv", type=Path, default=paths.solnet_macro_manifest_path)
    ap.add_argument("--plan-csv", type=Path, default=paths.solnet_macro_groupkfold_plan_path)
    ap.add_argument("--output-dir", type=Path,
                    default=paths.solnet_binary_evaluation_dir / "live_inference_validation")
    ap.add_argument("--mjpeg", type=Path, default=REPO_ROOT / "raw.mjpeg")
    ap.add_argument("--replay-seconds", type=float, default=20.0)
    ap.add_argument("--replay-fps", type=float, default=15.0)
    ap.add_argument("--ml-interval", type=float, default=1.0)
    ap.add_argument("--drone-video", type=Path, default=None)
    ap.add_argument("--allow-overwrite", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for output file names (keeps earlier reports)")
    args = ap.parse_args(argv)

    validate_output_dir(args.output_dir)
    suffix = f"_{args.tag}" if args.tag else ""
    report_path = args.output_dir / f"live_inference_validation_fold_{args.fold:02d}{suffix}.json"
    csv_path = args.output_dir / f"live_inference_predictions_fold_{args.fold:02d}{suffix}.csv"
    if csv_path.exists() and not args.allow_overwrite:
        raise FileExistsError(f"{csv_path} exists (pass --allow-overwrite)")
    if report_path.exists() and not args.allow_overwrite:
        raise FileExistsError(f"{report_path} exists (pass --allow-overwrite)")

    classifier = SolNetBinaryClassifier(model_path=args.model)
    classifier.warmup()
    split = classifier.checkpoint_info.get("split_strategy") or ""
    if not split.endswith(f"_fold_{args.fold:02d}"):
        raise ValueError(f"Checkpoint {split!r} does not belong to fold {args.fold}; held-out set would leak")

    plan = {int(r["fold_id"]): r for r in csv.DictReader(args.plan_csv.open("r", encoding="utf-8-sig"))}
    eval_sessions = set(plan[args.fold]["eval_clean_sessions"].split(";")) | set(
        plan[args.fold]["eval_dirty_sessions"].split(";"))
    offline_csv = (paths.solnet_binary_e2a_groupkfold_eval_dir / f"fold_{args.fold:02d}"
                   / f"fold_{args.fold:02d}_predictions.csv")

    rows, _ = run_image_tests(classifier, args.manifest_csv, offline_csv, eval_sessions)
    tests: dict[str, Any] = {}

    diffs = [r["preprocess_mean_abs_diff"] for r in rows]
    maxes = [r["preprocess_max_abs_diff"] for r in rows]
    tests["T1_preprocessing_parity"] = {
        "status": PASS if rows and max(maxes) <= MAX_ABS_PIXEL_DIFF else FAIL,
        "images": len(rows), "bit_identical_images": sum(m == 0 for m in maxes),
        "mean_abs_pixel_diff_mean": round(statistics.mean(diffs), 4), "max_abs_pixel_diff": max(maxes),
        "criterion": f"every live-preprocessed image equals the processed dataset image (max |diff| <= {MAX_ABS_PIXEL_DIFF})",
    }
    agree = sum(r["live_label"] == r["offline_label"] for r in rows) / len(rows)
    pdiff = [r["abs_dirty_pct_diff"] for r in rows]
    tests["T2_offline_parity"] = {
        "status": PASS if agree >= MIN_LABEL_AGREEMENT and max(pdiff) <= MAX_PROB_DIFF_PCT else FAIL,
        "label_agreement": round(agree, 4), "disagreements": sum(r["live_label"] != r["offline_label"] for r in rows),
        "abs_dirty_prob_diff_pct_mean": round(statistics.mean(pdiff), 3), "abs_dirty_prob_diff_pct_max": max(pdiff),
        "criterion": f"agreement >= {MIN_LABEL_AGREEMENT} and max |dP(dirty)| <= {MAX_PROB_DIFF_PCT} pct-points",
    }
    live_m, off_m = _metrics(rows, "live_label"), _metrics(rows, "offline_label")
    tests["T3_clean_and_dirty_heldout"] = {
        "status": PASS if live_m["clean_n"] and live_m["dirty_n"] and tests["T2_offline_parity"]["status"] == PASS else FAIL,
        "eval_sessions": sorted(eval_sessions), "live": live_m, "offline_e2a": off_m,
        "uncertain_count": sum(r["live_status"] == "uncertain" for r in rows),
        "criterion": "both classes present and live path reproduces the offline E2A result (T2)",
        "note": "PASS means the integration is faithful, not that the model is accurate enough for deployment.",
    }
    orient = {}
    for o in ("landscape", "portrait"):
        sub = [r for r in rows if r["orientation"] == o]
        orient[o] = {"live": _metrics(sub, "live_label"), "offline_e2a": _metrics(sub, "offline_label"),
                     "agreement": round(sum(r["live_label"] == r["offline_label"] for r in sub) / len(sub), 4) if sub else None}
    tests["T4_orientation"] = {
        "status": PASS if all(orient[o]["live"]["n"] for o in orient)
        and all((orient[o]["agreement"] or 0) >= MIN_LABEL_AGREEMENT for o in orient) else FAIL,
        **orient, "criterion": "both orientations present, letterboxed without distortion, live == offline",
    }
    if args.mjpeg and args.mjpeg.exists():
        replay = run_mjpeg_replay(classifier, args.mjpeg, args.replay_seconds, args.replay_fps, args.ml_interval)
        ok = (replay["inferences"] > 0 and replay["inference_errors"] == 0 and replay["seq_strictly_increasing"]
              and replay["frame_age_at_start_ms_max"] is not None
              and replay["frame_age_at_start_ms_max"] < 3 * replay["expected_gap_ms"] + 50
              and replay["camera_publish_gap_ms_max"] < replay["expected_gap_ms"] + 50)
        tests["T5_recorded_camera_replay"] = {"status": PASS if ok else FAIL, **replay,
                                              "criterion": "no errors, seq increasing, frame fresh at start "
                                                           "(< 3 frame periods + 50 ms), camera publishing never "
                                                           "delayed > 50 ms by ML"}
    else:
        tests["T5_recorded_camera_replay"] = {"status": BLOCKED, "reason": f"no recording at {args.mjpeg}"}
    if args.drone_video and args.drone_video.exists():
        tests["T6_drone_footage"] = {"status": BLOCKED, "reason": "drone-video evaluation not implemented; no labels"}
    else:
        tests["T6_drone_footage"] = {"status": BLOCKED, "reason": "no drone-camera footage available in the repo or dataset"}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"created": datetime.now().isoformat(timespec="seconds"), "checkpoint": classifier.checkpoint_info,
              "confidence_threshold_pct": classifier.confidence_threshold * 100, "scope": "binary clean/dirty only",
              "preprocessing": "BGR->RGB, LANCZOS letterbox grey-114 224x224, in-memory JPEG q95 4:4:4 round-trip, ToTensor, ImageNet normalize",
              "tests": tests}
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for name, t in tests.items():
        print(f"{name:30s} {t['status']}")
    print(f"Report: {report_path}\nPredictions: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

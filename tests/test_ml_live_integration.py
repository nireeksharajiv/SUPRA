"""Tests for the live binary SolNet inference path, the ML video worker and the preview overlay."""

from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml import inference as inf
from ml.inference import (
    SOLNET_BINARY_CLASS_NAMES,
    SolNetBinaryClassifier,
    letterbox_bgr_frame,
)
from ml.scripts.prepare_solnet_dataset import letterbox_resize_image
from ml.solnet_binary import IMAGENET_MEAN, IMAGENET_STD, create_solnet_binary_model
from ml.video_worker import SUPRAVideoWorker
from src.video.stream_reader import FramePacket
from tools import aruco_live


def _save_binary_ckpt(path: Path, classes=("clean", "dirty")) -> Path:
    torch.manual_seed(0)
    model = create_solnet_binary_model(pretrained=False, freeze_features=False)
    if len(classes) != 2:
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(classes))
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": list(classes),
            "class_to_idx": {c: i for i, c in enumerate(classes)},
            "image_size": 224,
            "architecture": "mobilenet_v3_small",
            "best_epoch": 1,
            "config": {"split_strategy": "test_fold_05", "right_angle_rotation": True,
                       "lighting_colour_augmentation": True, "seed": 47},
        },
        path,
    )
    return path


def _jpeg(seq: int) -> bytes:
    img = np.full((120, 160, 3), seq % 255, np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    return enc.tobytes()


class ThreadedFakeReader:
    """Latest-frame slot fed by its own thread at a fixed rate (StreamReader contract)."""

    def __init__(self, fps: float = 100.0, frames: int = 10_000):
        self.period, self.frames = 1.0 / fps, frames
        self.cond = threading.Condition()
        self.latest = None
        self.stop_event = threading.Event()
        self.gaps = []
        self._jpeg = _jpeg(7)

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        prev = None
        nxt = time.perf_counter()
        for seq in range(1, self.frames + 1):
            if self.stop_event.is_set():
                break
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            now = time.perf_counter()
            with self.cond:
                self.latest = FramePacket(self._jpeg, seq, time.time(), now, len(self._jpeg), 1, 0, seq)
                self.cond.notify_all()
            if prev is not None:
                self.gaps.append(now - prev)
            prev = now
            nxt += self.period

    def newest_seq(self):
        with self.cond:
            return self.latest.seq if self.latest else 0

    def get_latest(self, newer_than=0, timeout=None):
        with self.cond:
            if timeout:
                end = time.monotonic() + timeout
                while (self.latest is None or self.latest.seq <= newer_than) and not self.stop_event.is_set():
                    left = end - time.monotonic()
                    if left <= 0:
                        break
                    self.cond.wait(left)
            p = self.latest
        return p if p is not None and p.seq > newer_than else None


class RecordingClassifier:
    """Sleeps like a slow model and records which frame was newest when it started."""

    def __init__(self, reader, delay=0.0, fail=False):
        self.reader, self.delay, self.fail = reader, delay, fail
        self.calls = []

    def classify_frame(self, frame):
        self.calls.append(self.reader.newest_seq())
        if self.fail:
            raise RuntimeError("boom")
        time.sleep(self.delay)
        return {"predicted_class": "clean", "raw_prediction": "clean", "confidence": 90.0,
                "status": "classified", "model_trained": True, "inference_time_ms": self.delay * 1000,
                "probabilities": {"clean": 90.0, "dirty": 10.0}}


class TestLetterboxPreprocessing(unittest.TestCase):
    def test_matches_dataset_letterbox_for_landscape_and_portrait(self):
        rng = np.random.default_rng(0)
        for w, h in ((640, 360), (360, 640), (1920, 1080), (300, 300)):
            bgr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
            live = np.asarray(letterbox_bgr_frame(bgr))
            ref, *_ = letterbox_resize_image(Image.fromarray(bgr[:, :, ::-1].copy()))
            self.assertEqual(live.shape, (224, 224, 3))
            self.assertTrue(np.array_equal(live, np.asarray(ref)))

    def test_bgr_to_rgb_aspect_and_grey_114_padding(self):
        bgr = np.zeros((360, 640, 3), np.uint8)
        bgr[:, :] = (255, 0, 0)                       # pure blue in BGR
        out = np.asarray(letterbox_bgr_frame(bgr))
        self.assertEqual(out[112, 112].tolist(), [0, 0, 255])           # RGB blue
        self.assertEqual(out[0, 112].tolist(), [114, 114, 114])          # top padding
        self.assertEqual(out[223, 112].tolist(), [114, 114, 114])        # bottom padding
        self.assertEqual(int((out[:, 112] == [0, 0, 255]).all(axis=1).sum()), 126)  # 224*360/640, no stretch
        portrait = np.asarray(letterbox_bgr_frame(np.full((640, 360, 3), 200, np.uint8)))
        self.assertEqual(portrait[112, 0].tolist(), [114, 114, 114])     # side padding
        self.assertEqual(portrait[112, 112].tolist(), [200, 200, 200])

    def test_jpeg_roundtrip_equals_dataset_file_write_and_read(self):
        from ml.scripts.prepare_solnet_dataset import JPEG_QUALITY

        self.assertEqual(JPEG_QUALITY, 95)
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            for i, (w, h) in enumerate(((640, 360), (360, 640), (1280, 720))):
                bgr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
                bgr[: h // 2] = (40, 120, 200)                     # flat + noisy regions
                live = np.asarray(inf.preprocess_bgr_frame_like_dataset(bgr))
                # Reference: exactly what prepare_solnet_dataset did, via a real file
                canvas, *_ = letterbox_resize_image(Image.fromarray(bgr[:, :, ::-1].copy()))
                path = Path(tmp) / f"ref_{i}.jpg"
                canvas.save(path, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
                with Image.open(path) as im:
                    ref = np.asarray(im.convert("RGB"))
                self.assertEqual(live.shape, (224, 224, 3))
                self.assertTrue(np.array_equal(live, ref), f"not bit-identical for {w}x{h}")
                # and the round-trip is not a no-op (it really changes the pixels)
                self.assertFalse(np.array_equal(live, np.asarray(canvas)))

    def test_jpeg_roundtrip_uses_444_and_writes_no_files(self):
        from unittest import mock
        import io

        canvas = letterbox_bgr_frame(np.random.default_rng(4).integers(0, 255, (300, 500, 3), dtype=np.uint8))
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=95, subsampling=0)
        buf.seek(0)
        with Image.open(buf) as im:
            from PIL import JpegImagePlugin
            self.assertEqual(JpegImagePlugin.get_sampling(im), 0)        # 4:4:4
        real_open = open

        def guarded_open(*a, **k):
            raise AssertionError(f"file opened during preprocessing: {a[:1]}")

        with mock.patch("builtins.open", guarded_open), mock.patch("io.open", guarded_open):
            out = inf.jpeg_roundtrip_like_dataset(canvas)
        self.assertIs(open, real_open)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, (224, 224))

    def test_rejects_invalid_frames(self):
        for bad in (None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32), "x"):
            with self.assertRaises((ValueError, TypeError)):
                letterbox_bgr_frame(bad)


class TestSolNetBinaryClassifier(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ckpt = _save_binary_ckpt(Path(self.tmp.name) / "bin.pth")

    def tearDown(self):
        self.tmp.cleanup()

    def test_output_schema_mapping_and_percent_confidence(self):
        clf = SolNetBinaryClassifier(self.ckpt, device="cpu")
        self.assertEqual(clf.classes, SOLNET_BINARY_CLASS_NAMES)
        self.assertEqual(clf.class_to_idx, {"clean": 0, "dirty": 1})
        out = clf.classify_frame(np.random.default_rng(1).integers(0, 255, (360, 640, 3), dtype=np.uint8))
        self.assertEqual(set(out["probabilities"]), {"clean", "dirty"})
        self.assertAlmostEqual(sum(out["probabilities"].values()), 100.0, delta=0.05)
        self.assertTrue(50.0 <= out["confidence"] <= 100.0)
        self.assertEqual(out["confidence"], max(out["probabilities"].values()))
        self.assertEqual(out["dirty_probability"], out["probabilities"]["dirty"])
        self.assertEqual(out["confidence_scale"], "percent")
        self.assertEqual(out["model_type"], "solnet_binary")
        self.assertTrue(out["model_trained"])
        self.assertIn(out["raw_prediction"], ("clean", "dirty"))
        self.assertNotIn("damaged", str(out["probabilities"]))
        self.assertIn(out["status"], ("classified", "uncertain"))
        if out["status"] == "classified":
            self.assertEqual(out["predicted_class"], out["raw_prediction"])
        else:
            self.assertIsNone(out["predicted_class"])

    def test_threshold_controls_uncertain_status(self):
        frame = np.full((224, 224, 3), 90, np.uint8)
        low = SolNetBinaryClassifier(self.ckpt, confidence_threshold=0.5, device="cpu").classify_frame(frame)
        high = SolNetBinaryClassifier(self.ckpt, confidence_threshold=1.0, device="cpu").classify_frame(frame)
        self.assertEqual(low["status"], "classified")
        self.assertEqual(high["status"], "uncertain")
        self.assertIsNone(high["predicted_class"])
        with self.assertRaises(ValueError):
            SolNetBinaryClassifier(self.ckpt, confidence_threshold=0.4, device="cpu")

    def test_classifier_input_equals_eval_transform_of_dataset_style_image(self):
        clf = SolNetBinaryClassifier(self.ckpt, device="cpu")
        bgr = np.random.default_rng(5).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        expected = clf._eval_transform(inf.preprocess_bgr_frame_like_dataset(bgr)).unsqueeze(0)
        self.assertEqual(expected.dtype, torch.float32)            # preprocessing itself stays float32
        self.assertEqual(clf.preprocess(bgr).dtype, torch.float64)
        self.assertTrue(torch.equal(clf.preprocess(bgr).cpu(), expected.double()))
        no_jpeg = clf._eval_transform(letterbox_bgr_frame(bgr)).unsqueeze(0).double()
        self.assertFalse(torch.equal(clf.preprocess(bgr).cpu(), no_jpeg))

    def test_preprocess_is_imagenet_normalized_letterbox(self):
        clf = SolNetBinaryClassifier(self.ckpt, device="cpu")
        t = clf.preprocess(np.full((360, 640, 3), 50, np.uint8))
        self.assertEqual(tuple(t.shape), (1, 3, 224, 224))
        for c in range(3):
            self.assertAlmostEqual(float(t[0, c, 0, 0]), (114 / 255 - IMAGENET_MEAN[c]) / IMAGENET_STD[c], places=5)
            self.assertAlmostEqual(float(t[0, c, 112, 112]), (50 / 255 - IMAGENET_MEAN[c]) / IMAGENET_STD[c], places=5)

    def test_no_untrained_fallback_and_rejects_three_class(self):
        with self.assertRaises(FileNotFoundError):
            SolNetBinaryClassifier(Path(self.tmp.name) / "missing.pth", device="cpu")
        three = _save_binary_ckpt(Path(self.tmp.name) / "three.pth", ("clean", "damaged", "dusty"))
        with self.assertRaises(ValueError):
            SolNetBinaryClassifier(three, device="cpu")

    def test_three_class_path_unchanged(self):
        self.assertEqual(inf.CLASS_NAMES, ["clean", "damaged", "dusty"])
        self.assertEqual(inf.CONFIDENCE_THRESHOLD, 0.70)
        clf = inf.SUPRAClassifier(model_path=Path(self.tmp.name) / "none.pth", allow_untrained=True)
        out = clf.classify_frame(np.zeros((50, 60, 3), np.uint8))
        self.assertEqual(set(out), {"predicted_class", "raw_prediction", "confidence", "status",
                                    "model_trained", "inference_time_ms", "probabilities"})
        self.assertEqual(out["status"], "untrained_demo")


LIVE_CKPT = inf.get_solnet_binary_live_model_path()
CUDA = torch.cuda.is_available()


def _backend_settings():
    return {
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn.benchmark": torch.backends.cudnn.benchmark,
        "cudnn.deterministic": torch.backends.cudnn.deterministic,
        "cudnn.enabled": torch.backends.cudnn.enabled,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def _frames(n, seed=11):
    rng = np.random.default_rng(seed)
    shapes = [(360, 640), (640, 360), (720, 1280), (480, 480)]
    return [rng.integers(0, 255, (*shapes[i % 4], 3), dtype=np.uint8) for i in range(n)]


class TestBinaryDoublePrecision(unittest.TestCase):
    """float64 inference: batch-independent, matches a CPU float64 reference, no global side effects."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ckpt = LIVE_CKPT if LIVE_CKPT.exists() else _save_binary_ckpt(Path(cls.tmp.name) / "bin.pth")
        cls.device = "cuda" if CUDA else "cpu"
        cls.frames = _frames(16)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _batch_probs(self, clf, batch_size):
        x = torch.cat([clf.preprocess(f) for f in self.frames])
        out = []
        with torch.inference_mode():
            for i in range(0, len(x), batch_size):
                out.append(torch.softmax(clf.model(x[i:i + batch_size]), dim=1)[:, clf.positive_idx].cpu())
        return torch.cat(out)

    def test_model_and_input_are_float64(self):
        clf = SolNetBinaryClassifier(self.ckpt, device=self.device)
        self.assertEqual({p.dtype for p in clf.model.parameters()}, {torch.float64})
        self.assertEqual({b.dtype for b in clf.model.buffers() if b.is_floating_point()}, {torch.float64})
        self.assertEqual(clf.preprocess(self.frames[0]).dtype, torch.float64)
        self.assertEqual(clf.checkpoint_info["inference_dtype"], "float64")
        self.assertFalse(clf.model.training)

    def test_batch1_vs_batch16_consistent(self):
        torch.backends.cudnn.allow_tf32 = True          # PyTorch default; float64 must be immune to it
        clf = SolNetBinaryClassifier(self.ckpt, device=self.device)
        p1, p16 = self._batch_probs(clf, 1), self._batch_probs(clf, 16)
        self.assertLess(float((p1 - p16).abs().max()) * 100, 1e-6)   # percentage points
        # classify_frame (the live path) gives the same numbers
        live = torch.tensor([clf.classify_frame(f)["dirty_probability"] for f in self.frames], dtype=torch.float64)
        self.assertLessEqual(float((live - p16 * 100).abs().max()), 0.005 + 1e-9)   # rounding to 2 dp only

    def test_agrees_with_cpu_float64_reference(self):
        from ml.solnet_binary import load_solnet_binary_checkpoint

        clf = SolNetBinaryClassifier(self.ckpt, device=self.device)
        ref_model, *_ = load_solnet_binary_checkpoint(self.ckpt, device=torch.device("cpu"))
        ref_model = ref_model.double().eval()
        x = torch.cat([clf.preprocess(f).cpu() for f in self.frames])
        with torch.inference_mode():
            ref = torch.softmax(ref_model(x), dim=1)[:, 1]
        got = self._batch_probs(clf, 1)
        # Tolerance 1e-3 percentage points: PyTorch's CUDA Hardswish/Hardsigmoid kernels use a
        # float32-precision 1/6 constant even for float64 tensors (2.98e-8 relative error; the CPU
        # kernels are exact), which gives ~3.4e-5 pp on the real checkpoint. Any real precision
        # loss is still caught: plain float32 is ~7e-4 pp off, TF32 float32 up to ~3.7 pp.
        self.assertLess(float((got - ref).abs().max()) * 100, 1e-3)

    def test_global_backend_settings_unchanged(self):
        saved = _backend_settings()
        try:
            for tf32 in (True, False):
                torch.backends.cudnn.allow_tf32 = tf32
                torch.backends.cuda.matmul.allow_tf32 = not tf32
                before = _backend_settings()
                clf = SolNetBinaryClassifier(self.ckpt, device=self.device)
                clf.warmup()
                clf.classify_frame(self.frames[0])
                self.assertEqual(_backend_settings(), before)
        finally:
            torch.backends.cudnn.allow_tf32 = saved["cudnn.allow_tf32"]
            torch.backends.cuda.matmul.allow_tf32 = saved["cuda.matmul.allow_tf32"]
        self.assertEqual(_backend_settings(), saved)

    def test_three_class_path_stays_float32(self):
        binary = SolNetBinaryClassifier(self.ckpt, device=self.device)
        binary.classify_frame(self.frames[0])
        three = inf.SUPRAClassifier(model_path=Path(self.tmp.name) / "none.pth", allow_untrained=True)
        self.assertEqual({p.dtype for p in three.model.parameters()}, {torch.float32})
        x = inf.transform(np.zeros((50, 60, 3), np.uint8))     # 3-class transform starts with ToPILImage
        self.assertEqual(x.dtype, torch.float32)
        out = three.classify_frame(np.zeros((50, 60, 3), np.uint8))
        self.assertEqual(set(out["probabilities"]), {"clean", "damaged", "dusty"})
        self.assertEqual({p.dtype for p in binary.model.parameters()}, {torch.float64})
        self.assertIsNot(three.model, binary.model)


class TestVideoWorker(unittest.TestCase):
    def test_fetches_newest_frame_after_waiting_and_never_queues(self):
        reader = ThreadedFakeReader(fps=100).start()
        clf = RecordingClassifier(reader, delay=0.02)
        worker = SUPRAVideoWorker(reader, classifier=clf, inference_interval=0.3)
        worker.start()
        time.sleep(1.6)
        worker.stop()
        reader.stop_event.set()
        status = worker.get_status()
        res = status["latest_result"]
        self.assertGreaterEqual(status["inferences_completed"], 4)
        self.assertGreater(status["frames_skipped_total"], 50)      # latest-frame policy, no queue
        # Stale-frame fix: the frame was fresh when inference started (old code: ~300 ms old)
        self.assertLess(res["frame_age_at_start_ms"], 60)
        for key in ("frame_seq", "frame_part_index", "frame_arrival_time", "frame_arrival_mono",
                    "inference_started_mono", "inference_finished_mono", "decode_ms", "classify_ms",
                    "model_inference_ms", "arrival_to_result_ms", "result_age_s", "frame_age_s",
                    "frames_skipped_before", "prediction", "worker_time"):
            self.assertIn(key, res)
        self.assertGreaterEqual(res["result_age_s"], 0)
        self.assertGreaterEqual(res["frame_age_s"], res["result_age_s"])
        self.assertEqual(res["clock"], "perf_counter")

    def test_slow_ml_does_not_block_camera(self):
        reader = ThreadedFakeReader(fps=100).start()
        clf = RecordingClassifier(reader, delay=0.25)
        worker = SUPRAVideoWorker(reader, classifier=clf, inference_interval=0.0)
        worker.start()
        time.sleep(1.5)
        worker.stop()
        reader.stop_event.set()
        gaps = reader.gaps[5:]
        self.assertGreater(len(gaps), 100)                        # ~100 fps kept despite 4 inferences/s
        self.assertLess(float(np.median(gaps)), 0.015)
        status = worker.get_status()
        self.assertGreaterEqual(status["inferences_completed"], 3)
        self.assertGreater(status["frames_skipped_total"], 80)

    def test_processed_sequence_strictly_increasing(self):
        reader = ThreadedFakeReader(fps=50).start()
        seen = []
        worker = SUPRAVideoWorker(reader, classifier=RecordingClassifier(reader), inference_interval=0.05)
        worker.start()
        for _ in range(60):
            r = worker.get_latest_result()
            if r and (not seen or seen[-1] != r["frame_seq"]):
                seen.append(r["frame_seq"])
            time.sleep(0.02)
        worker.stop()
        reader.stop_event.set()
        self.assertGreater(len(seen), 5)
        self.assertTrue(all(b > a for a, b in zip(seen, seen[1:])))

    def test_errors_are_recorded_and_worker_survives(self):
        reader = ThreadedFakeReader(fps=50).start()
        worker = SUPRAVideoWorker(reader, classifier=RecordingClassifier(reader, fail=True), inference_interval=0.05)
        worker.start()
        time.sleep(0.5)
        status = worker.get_status()
        worker.stop()
        reader.stop_event.set()
        self.assertTrue(status["running"])
        self.assertGreater(status["inference_errors"], 2)
        self.assertIn("boom", status["last_error"])
        self.assertIsNone(status["latest_result"])


class TestPreviewIntegration(unittest.TestCase):
    def _result(self, status, cls, conf, p_dirty, age=0.2):
        return {"frame_seq": 10, "result_age_s": age,
                "prediction": {"model_type": "solnet_binary", "status": status,
                               "predicted_class": cls if status == "classified" else None,
                               "raw_prediction": cls, "confidence": conf, "dirty_probability": p_dirty,
                               "inference_time_ms": 8.0}}

    def test_overlay_text(self):
        text, colour = aruco_live.ml_binary_overlay(self._result("classified", "dirty", 91.2, 91.2), 12, 1.0)
        self.assertIn("DIRTY 91.2%", text)
        self.assertIn("2 behind", text)
        self.assertIn("[exp]", text)
        text, _ = aruco_live.ml_binary_overlay(self._result("classified", "clean", 80.0, 20.0), 10, 1.0)
        self.assertIn("CLEAN 80.0%", text)
        self.assertIn("P(dirty) 20.0%", text)
        text, _ = aruco_live.ml_binary_overlay(self._result("uncertain", "dirty", 61.0, 61.0), 10, 1.0)
        self.assertIn("UNCERTAIN (leans dirty 61.0%)", text)
        text, colour = aruco_live.ml_binary_overlay(self._result("classified", "clean", 80.0, 20.0, age=9.0), 10, 1.0)
        self.assertIn("STALE", text)
        self.assertEqual(colour, (0, 0, 255))
        for t in (text,):
            self.assertNotIn("crack", t.lower())
            self.assertNotIn("damaged", t.lower())

    def test_cli_rejects_binary_options_without_ml_binary(self):
        for argv in (["--url", "http://x/video", "--ml-model", "a.pth"],
                     ["--url", "http://x/video", "--ml", "--ml-threshold", "0.8"],
                     ["--url", "http://x/video", "--ml-binary", "--ml-threshold", "0.3"],
                     ["--url", "http://x/video", "--ml-binary", "--ml-demo"]):
            with self.assertRaises(SystemExit):
                aruco_live.main(argv)


if __name__ == "__main__":
    unittest.main()

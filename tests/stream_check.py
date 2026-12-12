r"""
SUPRA - tests/stream_check.py
=============================

Milestone 1 test for the wireless video link (IP Webcam -> laptop), built on
src/video/stream_reader.py. Measurement tool only: no ArUco, odometry or models.

Terms used in the report
------------------------
  Received FPS       valid frames ARRIVING at the laptop per second (reader thread)
  Processing FPS     frames this program HANDLED per second (main loop)
  Read batch         frames completed by one socket read; they share ONE timestamp
                     (the moment that read returned) - not individual arrival times
  Delivery           consecutive frames read within --burst-ms of each other;
                     a delivery of several frames = they reached this program together
  Stall              a gap between deliveries longer than --stall-ms
  Rejected part      a frame candidate that failed JPEG validation (never published).
                     Detected from FramePacket.part_index, which counts candidates that
                     reached validation (valid + rejected). Bytes discarded before a
                     candidate exists are counted as resyncs, not as rejected parts.
                     Lost (rejected) frames are reported separately from skipped ones.
  Skipped frame      arrived but was overwritten by a newer frame before the main
                     loop took it (latest-frame policy, by design). Classified as:
                       - same delivery : a newer frame arrived with it, so it could
                                         never have been processed
                       - while busy    : the next frame came later, while the main
                                         loop was still working on something else
  Time budget        where the main loop's wall-clock time went (adds up to 100 %)
  Socket reads       every read1() return of the reader thread: gaps between reads show
                     when DATA (not frames) stopped arriving; parse time = reader overhead
  Frame transfer     read time of a frame's first byte -> its last byte. Long transfer
                     times mean frames trickle in (link close to its capacity)
  Frame age          arrival -> end of processing/display. Laptop side only; it does
                     NOT include camera, phone encoding or Wi-Fi time, so it is NOT
                     end-to-end latency. Only --latency measures true latency.

The phone address and test settings come from config\stream_config.json
("stream_url"); --url overrides it for one run.

Run from the repository root (PowerShell):
  python tests\stream_check.py --seconds 300 --no-display        # acceptance run
  python tests\stream_check.py --seconds 60
  python tests\stream_check.py --seconds 60 --no-display
  python tests\stream_check.py --seconds 60 --load-ms 80
  python tests\stream_check.py --seconds 60 --latency
  python tests\stream_check.py --seconds 600
Options: --url, --preview-width 960, --display-fps 0 (0 = every frame), --stall-ms 250,
         --burst-ms 5, --record, --switch-interval (experiment: Python thread switch interval, s)
Keys: Q or Esc = stop. The summary is always printed and saved.

Outputs: logs\stream_check_<time>\  report.md (filled validation report), summary.json,
                                    frames.csv, arrivals.csv, reads.csv,
                                    frame_bytes.csv, run.log,
                                    bad_frames\ (payload, header, following bytes, report)
         recordings\stream_<time>\  original JPEGs (only with --record)
"""
import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import sys
import time
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2                      # noqa: E402
import numpy as np              # noqa: E402

from src.video.stream_reader import StreamReader, StreamState, decode_jpeg   # noqa: E402

DEFAULT_CONFIG = os.path.join(REPO_ROOT, "config", "stream_config.json")
DEFAULT_ACCEPTANCE = {"min_received_fps": 25.0, "max_malformed_frames": 0, "max_stalls_per_min": 1.0,
                      "max_disconnects": 0, "max_resyncs": 0, "min_processing_fps": 20.0}
WINDOW = "SUPRA stream check  (Q / Esc = stop)"
BUDGET_KEYS = ["idle_wait", "gui_idle", "bookkeeping", "decode", "load", "latency_read",
               "record", "preview", "imshow", "waitkey"]
log = logging.getLogger("supra.tests.stream_check")


# ====================================================================== optional latency clock
CLOCK_DICT = cv2.aruco.DICT_6X6_250     # different family from the row markers (DICT_4X4_50)
CLOCK_TICK = 0.010
CLOCK_TITLE = "CLOCK - point the phone camera here"


def clock_ids(counter):
    c = counter % (250 * 250)
    return c // 250, c % 250


def clock_process(epoch, stop_event):
    """Separate process, so a slow main loop can never freeze the clock."""
    d = cv2.aruco.getPredefinedDictionary(CLOCK_DICT)
    size, pad, last = 260, 40, -1
    cv2.namedWindow(CLOCK_TITLE, cv2.WINDOW_AUTOSIZE)
    while not stop_event.is_set():
        c = int((time.time() - epoch) / CLOCK_TICK)
        if c != last:
            hi, lo = clock_ids(c)
            img = np.full((size + 2 * pad + 50, 2 * size + 3 * pad), 255, np.uint8)
            img[pad:pad + size, pad:pad + size] = cv2.aruco.generateImageMarker(d, hi, size)
            img[pad:pad + size, 2 * pad + size:2 * pad + 2 * size] = cv2.aruco.generateImageMarker(d, lo, size)
            cv2.putText(img, f"{c * CLOCK_TICK:10.2f} s", (pad, size + pad + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
            cv2.imshow(CLOCK_TITLE, img)
            last = c
        cv2.waitKey(1)
    cv2.destroyAllWindows()


class ClockReader:
    def __init__(self, epoch):
        self.epoch = epoch
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(CLOCK_DICT),
                                           cv2.aruco.DetectorParameters())

    def read(self, frame_bgr, now):
        corners, ids, _ = self.det.detectMarkers(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        if ids is None or len(ids) != 2:
            return None
        pairs = sorted((c.reshape(4, 2)[:, 0].mean(), int(i)) for c, i in zip(corners, ids.flatten()))
        c = pairs[0][1] * 250 + pairs[1][1]
        period = 250 * 250
        c += period * round((int((now - self.epoch) / CLOCK_TICK) - c) / period)
        shown = self.epoch + c * CLOCK_TICK
        return shown if 0.0 <= now - shown < 10.0 else None


# ====================================================================== helpers
class LogCollector:
    """Copies new entries from one of the reader's ring buffers (key = entry[0], increasing)."""

    def __init__(self, getter):
        self.getter, self.rows, self.last = getter, [], 0

    def update(self):
        for row in self.getter():
            if row[0] > self.last:
                self.rows.append(row)
                self.last = row[0]


class ArrivalCollector:
    """Keeps every arrival entry (the reader only keeps its most recent 6000).
    Entry: (arrival_time, arrival_mono, seq, size_bytes, frames_in_read)."""

    def __init__(self, extra=()):
        self.rows = []
        self.last_seq = 0
        self.last_update = 0.0
        self.extra = list(extra)     # other LogCollectors updated at the same time

    def update(self, reader, force=False, every=0.25):
        now = time.perf_counter()
        if not force and now - self.last_update < every:
            return
        self.last_update = now
        for row in reader.arrival_history():
            if row[2] > self.last_seq:
                self.rows.append(row)
                self.last_seq = row[2]
        for extra in self.extra:
            extra.update()

    def fps_last_second(self):
        now = time.perf_counter()
        n, i = 0, len(self.rows) - 1
        while i >= 0 and now - self.rows[i][1] < 1.0:
            n += 1
            i -= 1
        return n


def pct(values, p):
    return float(np.percentile(values, p)) if len(values) else float("nan")


def stats_line(values, unit="ms"):
    if not len(values):
        return "n/a"
    return f"median {pct(values, 50):7.1f} {unit} | p95 {pct(values, 95):7.1f} {unit} | max {max(values):8.1f} {unit}"


def busy_wait(ms):
    """Artificial processing load: keeps the CPU busy like a model would."""
    end = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < end:
        pass


def ipwebcam_settings(stream_url):
    """Best effort: IP Webcam reports its settings at /status.json."""
    base = stream_url.rsplit("/", 1)[0] if stream_url.rstrip("/").endswith("video") else stream_url
    try:
        data = json.loads(urllib.request.urlopen(base.rstrip("/") + "/status.json", timeout=3).read().decode("utf-8"))
        cur = data.get("curvals", {})
        keep = ["video_size", "quality", "fps_limit", "orientation", "focusmode", "zoom", "night_vision",
                "exposure_lock", "whitebalance_lock", "video_connections"]
        return {k: cur[k] for k in keep if k in cur} or cur
    except Exception as exc:
        return {"unavailable": str(exc)}


def load_config(path):
    """Read config/stream_config.json. Returns {} if the file is missing or empty."""
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


_STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
             14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
             49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,
           7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
           39, 46, 53, 60, 61, 54, 47, 55, 62, 63]


def jpeg_header_info(jpg):
    """Image size from the SOF header and the IJG-equivalent quality estimated from the
    luminance quantisation table (how the phone actually encoded, whatever the UI says)."""
    pos, dims, quality = 2, None, None
    while pos + 4 <= len(jpg) and jpg[pos] == 0xFF:
        m = jpg[pos + 1]
        if m == 0xFF:
            pos += 1
            continue
        seg_len = int.from_bytes(jpg[pos + 2:pos + 4], "big")
        if m == 0xDB and quality is None:
            seg = jpg[pos + 4:pos + 2 + seg_len]
            if seg and seg[0] == 0x00 and len(seg) >= 65:          # 8-bit table, id 0 = luminance
                natural = [0] * 64
                for i, v in enumerate(seg[1:65]):
                    natural[_ZIGZAG[i]] = v
                scale = float(np.median([natural[i] * 100.0 / _STD_LUMA[i] for i in range(64)]))
                quality = round(100 - scale / 2) if scale <= 100 else round(5000 / scale)
        if m in (0xC0, 0xC1, 0xC2) and pos + 9 <= len(jpg):
            dims = (int.from_bytes(jpg[pos + 7:pos + 9], "big"), int.from_bytes(jpg[pos + 5:pos + 7], "big"))
        if m == 0xDA:
            break
        pos += 2 + seg_len
    return dims, quality


def process_resources(wall_s):
    """CPU use of this whole process (all threads) and peak memory, using the standard library only."""
    t = os.times()
    cpu_pct = round(100.0 * (t.user + t.system) / wall_s, 1) if wall_s > 0 else None
    peak_mb = None
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                        ctypes.byref(pmc), pmc.cb):
                peak_mb = round(pmc.PeakWorkingSetSize / 1e6, 1)
        else:
            import resource
            peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3, 1)   # Linux: KB
    except Exception:
        peak_mb = None
    return {"cpu_pct_of_one_core": cpu_pct, "peak_memory_mb": peak_mb,
            "note": "whole Python process incl. reader thread and preview; one fully used core = 100 %"}


def make_preview(frame, width, lines):
    """Small copy for display; overlay drawn on the small copy only."""
    h, w = frame.shape[:2]
    if width and w > width:
        small = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    else:
        small = frame.copy()
    bar = 22 * len(lines) + 8
    cv2.rectangle(small, (0, 0), (small.shape[1], bar), (0, 0, 0), -1)
    for i, (text, colour) in enumerate(lines):
        cv2.putText(small, text, (6, 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return small


def setup_logging(run_dir):
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(), logging.FileHandler(os.path.join(run_dir, "run.log"), encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)


def key_pressed_quit(key):
    return key in (ord("q"), ord("Q"), 27)


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description="SUPRA Milestone 1 - wireless stream check")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="settings file (default config/stream_config.json)")
    ap.add_argument("--url", default=None, help="IP Webcam stream URL ending in /video (overrides the config)")
    ap.add_argument("--seconds", type=float, default=0, help="test length; 0 = until Q/Esc")
    ap.add_argument("--load-ms", type=float, default=0.0, help="artificial processing delay per frame")
    ap.add_argument("--stall-ms", type=float, default=None, help="gap between deliveries counted as a stall (250)")
    ap.add_argument("--burst-ms", type=float, default=None, help="frames read within this time form one delivery (5)")
    ap.add_argument("--preview-width", type=int, default=None, help="preview window width in pixels, 0 = full (960)")
    ap.add_argument("--display-fps", type=float, default=0.0, help="max preview refresh rate (0 = every processed frame)")
    ap.add_argument("--latency", action="store_true", help="measure true latency with the CLOCK window")
    ap.add_argument("--record", action="store_true", help="save original JPEGs to recordings/")
    ap.add_argument("--no-display", action="store_true", help="no preview window")
    ap.add_argument("--switch-interval", type=float, default=0.0,
                    help="experiment: Python thread switch interval in seconds (default leaves Python's 0.005)")
    ap.add_argument("--epoch", type=float, default=None, help=argparse.SUPPRESS)   # automated tests only
    args = ap.parse_args()

    cfg = load_config(args.config)
    chk = cfg.get("check", {})
    args.stall_ms = args.stall_ms if args.stall_ms is not None else float(chk.get("stall_ms", 250.0))
    args.burst_ms = args.burst_ms if args.burst_ms is not None else float(chk.get("burst_ms", 5.0))
    args.preview_width = args.preview_width if args.preview_width is not None else int(chk.get("preview_width", 960))
    args.url = args.url or cfg.get("stream_url")
    if not args.url or "PHONE_IP" in args.url:
        sys.exit("No phone address: set \"stream_url\" in config\\stream_config.json "
                 "(e.g. http://192.168.1.23:8080/video) or pass --url.")
    no_notes = lambda d: {k: v for k, v in (d or {}).items() if not k.startswith("_")}   # skip "_help" notes
    args.acceptance = {**DEFAULT_ACCEPTANCE, **no_notes(cfg.get("acceptance"))}
    args.expected_settings = no_notes(cfg.get("expected_ipwebcam_settings"))
    args.device = cfg.get("reference_device", "")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(REPO_ROOT, "logs", f"stream_check_{stamp}")
    os.makedirs(run_dir, exist_ok=True)
    rec_dir = os.path.join(REPO_ROOT, "recordings", f"stream_{stamp}")
    if args.record:
        os.makedirs(rec_dir, exist_ok=True)
    setup_logging(run_dir)
    if args.switch_interval > 0:
        sys.setswitchinterval(args.switch_interval)
    log.info("Python thread switch interval: %.4f s", sys.getswitchinterval())
    settings = ipwebcam_settings(args.url)
    log.info("URL %s | load %.0f ms | display %s | latency %s | record %s",
             args.url, args.load_ms, not args.no_display, args.latency, args.record)
    log.info("IP Webcam settings: %s", settings)
    settings_check = {}
    for k, want in args.expected_settings.items():
        got = settings.get(k)
        settings_check[k] = {"expected": want, "reported": got, "match": str(got) == str(want)}
        if got is not None and str(got) != str(want):
            log.warning("IP Webcam setting %s = %r, expected %r (config)", k, got, want)
    args.settings_check = settings_check

    epoch = args.epoch if args.epoch is not None else time.time()
    stop_event, clock = mp.Event(), None
    if args.latency:
        clock = mp.Process(target=clock_process, args=(epoch, stop_event), daemon=True)
        clock.start()
        log.info("CLOCK window opened - point the phone at it so both squares fill most of the view")
    clock_reader = ClockReader(epoch) if args.latency else None

    rcfg = cfg.get("reader", {})
    reader = StreamReader(args.url, bad_frame_dir=os.path.join(run_dir, "bad_frames"),
                          connect_timeout=float(rcfg.get("connect_timeout_s", 5.0)),
                          read_timeout=float(rcfg.get("read_timeout_s", 3.0)),
                          reconnect_delay=float(rcfg.get("reconnect_delay_s", 1.0)),
                          max_reconnect_delay=float(rcfg.get("max_reconnect_delay_s", 10.0)),
                          username=rcfg.get("username"), password=rcfg.get("password"))
    args.jpeg_info = None
    reads = LogCollector(reader.read_log)
    frame_bytes = LogCollector(reader.frame_log)
    collector = ArrivalCollector(extra=(reads, frame_bytes))
    budget = dict.fromkeys(BUDGET_KEYS, 0.0)
    rows, proc_marks = [], []
    last_seq, skipped, frames_shown = 0, 0, 0
    last_part, rejected_seen = 0, 0
    last_show, last_decode, last_latency = 0.0, 0.0, None
    show_interval = 1.0 / args.display_fps if args.display_fps > 0 else 0.0

    reader.start()
    t_start = time.time()
    loop_start = time.perf_counter()
    try:
        while True:
            if args.seconds and time.time() - t_start >= args.seconds:
                break

            t0 = time.perf_counter()
            collector.update(reader)
            t1 = time.perf_counter()
            packet = reader.get_latest(newer_than=last_seq, timeout=0.02)
            t2 = time.perf_counter()
            budget["bookkeeping"] += t1 - t0
            budget["idle_wait"] += t2 - t1

            if packet is None:
                if not args.no_display:
                    k = cv2.waitKey(1) & 0xFF
                    budget["gui_idle"] += time.perf_counter() - t2
                    if key_pressed_quit(k):
                        break
                continue

            if args.jpeg_info is None:
                args.jpeg_info = jpeg_header_info(packet.jpeg)
            skipped_now = max(0, packet.seq - last_seq - 1)
            skipped += skipped_now
            # part_index advances for valid AND rejected candidates; the excess over seq = rejected ones
            rejected_now = max(0, (packet.part_index - last_part) - (packet.seq - last_seq)) if packet.part_index else 0
            rejected_seen += rejected_now
            last_seq, last_part = packet.seq, packet.part_index

            t_dec0 = time.perf_counter()
            frame = decode_jpeg(packet.jpeg)
            t_dec1 = time.perf_counter()
            budget["decode"] += t_dec1 - t_dec0
            if frame is None:
                log.warning("Frame %d could not be decoded (%d bytes)", packet.seq, packet.size_bytes)
                continue
            last_decode = (t_dec1 - t_dec0) * 1000

            if args.load_ms > 0:
                busy_wait(args.load_ms)
            t_load = time.perf_counter()
            budget["load"] += t_load - t_dec1

            shown = None
            if clock_reader is not None:
                shown = clock_reader.read(frame, time.time())
                if shown is not None:
                    last_latency = (time.time() - shown) * 1000
            t_lat = time.perf_counter()
            budget["latency_read"] += t_lat - t_load

            fname = ""
            if args.record:
                fname = f"{packet.seq:07d}.jpg"
                with open(os.path.join(rec_dir, fname), "wb") as f:
                    f.write(packet.jpeg)
            t_rec = time.perf_counter()
            budget["record"] += t_rec - t_lat

            proc_marks = [m for m in proc_marks if t_rec - m < 1.0] + [t_rec]
            preview_ms = imshow_ms = waitkey_ms = 0.0
            displayed = False
            quit_now = False
            if not args.no_display and (t_rec - last_show >= show_interval):
                st = reader.stats()
                since_arrival = (t_rec - collector.rows[-1][1]) * 1000 if collector.rows else 0.0
                ok = st["state"] == StreamState.CONNECTED and since_arrival <= args.stall_ms
                lines = [
                    (f"{st['state']}  disconnects {st['disconnects']}  bad frames {st['bad_frames']}"
                     + ("  STALL" if since_arrival > args.stall_ms else ""), (0, 255, 0) if ok else (0, 0, 255)),
                    (f"received {collector.fps_last_second():2d} fps   processed {len(proc_marks):2d} fps", (255, 255, 255)),
                    (f"seq {packet.seq}  read batch {packet.frames_in_read}  skipped total {skipped}", (255, 255, 255)),
                    (f"decode {last_decode:.1f} ms  load {args.load_ms:.0f} ms  "
                     f"age {(t_rec - packet.arrival_mono) * 1000:.0f} ms (laptop side only)", (255, 255, 255)),
                ]
                if args.latency:
                    lines.append((f"scene->screen latency {last_latency:.0f} ms" if last_latency is not None
                                  else "latency: clock not visible", (0, 255, 255)))
                small = make_preview(frame, args.preview_width, lines)
                t_prev = time.perf_counter()
                cv2.imshow(WINDOW, small)
                t_show = time.perf_counter()
                k = cv2.waitKey(1) & 0xFF
                t_key = time.perf_counter()
                preview_ms, imshow_ms, waitkey_ms = (t_prev - t_rec) * 1000, (t_show - t_prev) * 1000, (t_key - t_show) * 1000
                budget["preview"] += t_prev - t_rec
                budget["imshow"] += t_show - t_prev
                budget["waitkey"] += t_key - t_show
                last_show, displayed = t_rec, True
                frames_shown += 1
                quit_now = key_pressed_quit(k)
            t_end = time.perf_counter()

            t_b = time.perf_counter()
            rows.append({
                "seq": packet.seq, "part_index": packet.part_index, "rejected_before": rejected_now,
                "frames_in_read": packet.frames_in_read, "index_in_read": packet.index_in_read,
                "skipped_before": skipped_now, "file": fname, "arrival_time": round(packet.arrival_time, 4),
                "size_bytes": packet.size_bytes, "width": frame.shape[1], "height": frame.shape[0],
                "wait_ms": round((t_dec0 - packet.arrival_mono) * 1000, 2),
                "decode_ms": round((t_dec1 - t_dec0) * 1000, 2),
                "load_ms": round((t_load - t_dec1) * 1000, 2),
                "latency_read_ms": round((t_lat - t_load) * 1000, 2),
                "preview_ms": round(preview_ms, 2), "imshow_ms": round(imshow_ms, 2),
                "waitkey_ms": round(waitkey_ms, 2), "displayed": int(displayed),
                "age_at_end_ms": round((t_end - packet.arrival_mono) * 1000, 2),
                "clock_shown": "" if shown is None else round(shown, 4),
                "latency_arrival_ms": "" if shown is None else round((packet.arrival_time - shown) * 1000, 1),
                "latency_end_ms": "" if shown is None else round((packet.arrival_time - shown) * 1000
                                                                 + (t_end - packet.arrival_mono) * 1000, 1),
                "_t_end": t_end,
            })
            budget["bookkeeping"] += time.perf_counter() - t_b
            if quit_now:
                break
    except KeyboardInterrupt:
        log.info("Stopped with Ctrl+C")
    finally:
        loop_wall = time.perf_counter() - loop_start
        reader.stop()
        collector.update(reader, force=True)
        stop_event.set()
        if clock is not None:
            clock.join(timeout=2)
        cv2.destroyAllWindows()

    summarise(args, reader, collector, rows, skipped, frames_shown, budget, loop_wall,
              t_start, run_dir, rec_dir, settings, reads.rows, frame_bytes.rows)


# ====================================================================== analysis
def delivery_groups(mono, burst_s):
    """Group consecutive arrivals closer than burst_s. Returns list of (first_idx, last_idx)."""
    groups, start = [], 0
    for i in range(1, len(mono)):
        if mono[i] - mono[i - 1] > burst_s:
            groups.append((start, i - 1))
            start = i
    groups.append((start, len(mono) - 1))
    return groups


def summarise(args, reader, collector, rows, skipped, frames_shown, budget, loop_wall,
              t_start, run_dir, rec_dir, settings, read_rows=(), frame_byte_rows=()):
    arrivals = collector.rows
    with open(os.path.join(run_dir, "reads.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["read_index", "read_time", "read_mono", "bytes", "blocked_ms", "parse_ms", "frames_completed"])
        w.writerows(read_rows)
    with open(os.path.join(run_dir, "frame_bytes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "first_byte_mono", "last_byte_mono", "size_bytes", "conn_offset", "transfer_ms"])
        w.writerows([r + (round((r[2] - r[1]) * 1000, 2) if r[1] is not None else "",) for r in frame_byte_rows])
    with open(os.path.join(run_dir, "arrivals.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["read_time", "read_mono", "seq", "size_bytes", "frames_in_read"])
        w.writerows(arrivals)
    with open(os.path.join(run_dir, "frames.csv"), "w", newline="", encoding="utf-8") as f:
        if rows:
            fields = [k for k in rows[0] if not k.startswith("_")]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    st = reader.stats()
    events = [{"t_s": round(t - t_start, 2), "event": k, "detail": d} for t, k, d in reader.events()]
    if len(rows) < 2 or len(arrivals) < 2:
        print("\nNo usable frames. Check that IP Webcam's server is running, the URL is correct,")
        print("and that the URL opens in a browser on this laptop. Connection log:")
        for e in events[-5:]:
            print("  ", e)
        return

    mono = np.array([a[1] for a in arrivals])
    seqs = np.array([a[2] for a in arrivals])
    sizes = np.array([a[3] for a in arrivals])
    in_read = np.array([a[4] for a in arrivals])
    span = mono[-1] - mono[0]
    minutes = span / 60.0
    received_fps = (seqs[-1] - seqs[0]) / span if span > 0 else float("nan")
    proc_span = rows[-1]["_t_end"] - rows[0]["_t_end"]
    processing_fps = (len(rows) - 1) / proc_span if proc_span > 0 else float("nan")

    # frame-level gaps (include the 0 ms gaps inside read batches)
    frame_gaps = np.diff(mono) * 1000
    # deliveries
    groups = delivery_groups(mono, args.burst_ms / 1000.0)
    g_sizes = np.array([b - a + 1 for a, b in groups])
    g_starts = np.array([mono[a] for a, _ in groups])
    g_ends = np.array([mono[b] for _, b in groups])
    delivery_interval = np.diff(g_starts) * 1000
    quiet_gaps = (g_starts[1:] - g_ends[:-1]) * 1000          # time with nothing arriving
    stall_mask = quiet_gaps > args.stall_ms
    stall_time = float(quiet_gaps[stall_mask].sum()) / 1000.0
    size_hist = {"1": int((g_sizes == 1).sum()), "2": int((g_sizes == 2).sum()),
                 "3": int((g_sizes == 3).sum()), "4+": int((g_sizes >= 4).sum())}

    # skipped frame classification
    group_of = {}
    for gi, (a, b) in enumerate(groups):
        for i in range(a, b + 1):
            group_of[int(seqs[i])] = gi
    skip_same, skip_busy, skip_unknown = 0, 0, 0
    prev = 0
    for r in rows:
        s = r["seq"]
        if True:
            for k in range(prev + 1, s):
                if k in group_of and (k + 1) in group_of:
                    if group_of[k] == group_of[k + 1]:
                        skip_same += 1
                    else:
                        skip_busy += 1
                else:
                    skip_unknown += 1
        prev = s

    downtime, down_since = 0.0, None
    for t, k, _ in reader.events():
        if k == "disconnected":
            down_since = t
        elif k == "connected" and down_since is not None:
            downtime += t - down_since
            down_since = None

    # socket level (independent of JPEG framing)
    if len(read_rows) > 1:
        r_mono = np.array([r[2] for r in read_rows])
        r_bytes = np.array([r[3] for r in read_rows])
        r_gaps = np.diff(r_mono) * 1000
        r_parse = np.array([r[5] for r in read_rows])
        quiet100 = r_gaps[r_gaps > 100]
        quiet250 = r_gaps[r_gaps > args.stall_ms]
        socket = {"reads": len(read_rows), "reads_per_s": round(len(read_rows) / span, 1) if span > 0 else None,
                  "mean_bytes_per_read": int(r_bytes.mean()),
                  "read_gap_ms": {"median": round(pct(r_gaps, 50), 2), "p95": round(pct(r_gaps, 95), 1),
                                  "max": round(float(r_gaps.max()), 1)},
                  "quiet_over_100ms": {"count": int(len(quiet100)), "total_s": round(float(quiet100.sum()) / 1000, 2)},
                  "quiet_over_stall_ms": {"count": int(len(quiet250)), "total_s": round(float(quiet250.sum()) / 1000, 2)},
                  "parse_ms_per_read": {"median": round(pct(r_parse, 50), 3), "p95": round(pct(r_parse, 95), 3),
                                        "max": round(float(r_parse.max()), 2)},
                  "parse_total_s": round(float(r_parse.sum()) / 1000, 3)}
    else:
        r_gaps, socket = np.array([]), None
    xfer = [(b - a) * 1000 for _, a, b, _, _ in frame_byte_rows if a is not None and b is not None]
    link_busy_pct = round(100 * sum(xfer) / 1000 / span, 1) if xfer and span > 0 else None

    # malformed frames vs. stalls (reader events carry the wall time of each bad frame)
    stall_walls = [arrivals[groups[i][1]][0] for i in np.where(stall_mask)[0]] if len(groups) > 1 else []
    bad_list = []
    for t, k, detail in reader.events():
        if k == "bad_frame":
            near = min((abs(t - sw) for sw in stall_walls), default=None)
            bad_list.append({"t_s": round(t - t_start, 2), "detail": detail,
                             "nearest_stall_s": None if near is None else round(near, 2)})

    col = lambda key: [r[key] for r in rows]
    shown_rows = [r for r in rows if r["displayed"]]
    lat = [r for r in rows if r["clock_shown"] != "" and r["_t_end"] - rows[0]["_t_end"] >= 1.0]
    lat_arr = [r["latency_arrival_ms"] for r in lat]
    lat_end = [r["latency_end_ms"] for r in lat]

    accounted = sum(budget.values())
    budget_ms = {k: round(v * 1000, 1) for k, v in budget.items()}
    budget_ms["other"] = round((loop_wall - accounted) * 1000, 1)
    budget_pct = {k: round(100 * v / (loop_wall * 1000), 1) for k, v in budget_ms.items()}

    summary = {
        "url": args.url, "ipwebcam_settings": settings,
        "options": {"load_ms": args.load_ms, "display": not args.no_display, "preview_width": args.preview_width,
                    "display_fps": args.display_fps, "stall_ms": args.stall_ms, "burst_ms": args.burst_ms,
                    "latency": args.latency, "record": args.record},
        "duration_s": round(span, 1), "resolution": f"{rows[0]['width']}x{rows[0]['height']}",
        "frames_received": int(st["frames_received"]), "frames_processed": len(rows),
        "frames_displayed": frames_shown, "skipped_frames": int(skipped),
        "skipped_same_delivery": skip_same, "skipped_while_busy": skip_busy, "skipped_unclassified": skip_unknown,
        "received_fps": round(received_fps, 2), "processing_fps": round(processing_fps, 2),
        "mean_frame_kb": round(float(sizes.mean()) / 1024, 1),
        "bitrate_mbit_s": round(float(sizes.sum()) * 8 / 1e6 / span, 2) if span > 0 else None,
        "read_batches": {"socket_reads": st["socket_reads"],
                         "frames_sharing_a_read_pct": round(100 * float((in_read > 1).mean()), 1),
                         "max_frames_in_one_read": int(in_read.max())},
        "frame_gaps_ms": {"median": round(pct(frame_gaps, 50), 1), "p95": round(pct(frame_gaps, 95), 1),
                          "max": round(float(frame_gaps.max()), 1),
                          "note": "includes 0 ms gaps inside read batches; read-batch timestamps"},
        "deliveries": {"count": len(groups), "per_second": round(len(groups) / span, 2) if span > 0 else None,
                       "frames_per_delivery_mean": round(float(g_sizes.mean()), 2),
                       "frames_per_delivery_max": int(g_sizes.max()), "size_histogram": size_hist,
                       "interval_ms": {"median": round(pct(delivery_interval, 50), 1),
                                       "p95": round(pct(delivery_interval, 95), 1),
                                       "max": round(float(delivery_interval.max()), 1) if len(delivery_interval) else None}},
        "stalls": {"count": int(stall_mask.sum()),
                   "per_min": round(float(stall_mask.sum()) / minutes, 2) if minutes > 0 else None,
                   "total_s": round(stall_time, 2), "pct_of_time": round(100 * stall_time / span, 1) if span > 0 else None,
                   "longest_ms": sorted([round(float(x), 1) for x in quiet_gaps[stall_mask]], reverse=True)[:5]},
        "connection": {"disconnects": st["disconnects"], "connects": st["connects"],
                       "connect_attempts": st["connect_attempts"],
                       "failed_connect_attempts": sum(1 for e in events if e["event"] == "connect_failed"),
                       "partial_parts_dropped": st["partial_parts_dropped"],
                       "downtime_s": round(downtime, 1), "last_error": st["last_error"], "events": events},
        "reader_buffer": {"peak_bytes": st["buffer_peak_bytes"], "largest_frame_bytes": int(sizes.max()),
                          "peak_vs_largest_frame": round(st["buffer_peak_bytes"] / max(1, int(sizes.max())), 2),
                          "note": "unparsed bytes held by the reader; latest-frame slot holds 1 frame; "
                                  "history/log rings are fixed-size"},
        "parser": {k: st[k] for k in ("parse_mode", "parts_total", "parts_rejected", "frames_by_length",
                                      "frames_by_delimiter", "frames_by_markers", "bad_frames", "bad_frame_reasons",
                                      "length_mismatches", "resyncs")},
        "lost_frames": {"rejected_parts_total": st["parts_rejected"],
                        "rejected_parts_rate_pct": round(100 * st["parts_rejected"] / st["parts_total"], 3)
                        if st["parts_total"] else None,
                        "processed_frames_preceded_by_rejects": sum(1 for r in rows if r["rejected_before"] > 0),
                        "rejected_parts_between_processed_frames": sum(r["rejected_before"] for r in rows)},
        "per_frame_ms": {k: {"median": round(pct(col(k), 50), 2), "p95": round(pct(col(k), 95), 2)}
                         for k in ("wait_ms", "decode_ms", "load_ms", "latency_read_ms")},
        "per_displayed_frame_ms": {k: {"median": round(pct([r[k] for r in shown_rows], 50), 2),
                                       "p95": round(pct([r[k] for r in shown_rows], 95), 2)}
                                   for k in ("preview_ms", "imshow_ms", "waitkey_ms")} if shown_rows else None,
        "frame_age_at_end_ms": {"median": round(pct(col("age_at_end_ms"), 50), 1),
                                "p95": round(pct(col("age_at_end_ms"), 95), 1),
                                "note": "laptop side only, NOT end-to-end latency"},
        "time_budget_ms": budget_ms, "time_budget_pct": budget_pct, "loop_wall_s": round(loop_wall, 2),
        "latency_samples": len(lat),
        "latency_scene_to_arrival_ms": {"median": round(pct(lat_arr, 50), 1), "p95": round(pct(lat_arr, 95), 1)} if lat else None,
        "latency_scene_to_end_ms": {"median": round(pct(lat_end, 50), 1), "p95": round(pct(lat_end, 95), 1)} if lat else None,
        "recordings": rec_dir if args.record else None,
        "socket": socket,
        "frame_transfer_ms": {"median": round(pct(xfer, 50), 1), "p95": round(pct(xfer, 95), 1),
                              "max": round(max(xfer), 1), "link_busy_pct": link_busy_pct} if xfer else None,
        "bad_frame_events": bad_list,
        "python_switch_interval_s": sys.getswitchinterval(),
        "device": args.device,
        "settings_check": args.settings_check,
        "jpeg_stream": {"sof_size": f"{args.jpeg_info[0][0]}x{args.jpeg_info[0][1]}" if args.jpeg_info and args.jpeg_info[0] else None,
                        "estimated_quality_ijg": args.jpeg_info[1] if args.jpeg_info else None,
                        "note": "estimated from the first frame's luminance quantisation table"},
        "resources": process_resources(loop_wall),
    }
    acc = args.acceptance
    buffer_ok = st["buffer_peak_bytes"] <= 4 * int(sizes.max()) + 65536
    summary["acceptance"] = [
        {"metric": "Received FPS", "target": f">= {acc['min_received_fps']:g}", "measured": summary["received_fps"],
         "pass": bool(received_fps >= acc["min_received_fps"])},
        {"metric": "Malformed frames", "target": f"<= {acc['max_malformed_frames']:g}", "measured": st["bad_frames"],
         "pass": bool(st["bad_frames"] <= acc["max_malformed_frames"])},
        {"metric": f"Stalls > {args.stall_ms:.0f} ms per minute", "target": f"<= {acc['max_stalls_per_min']:g}",
         "measured": summary["stalls"]["per_min"], "pass": bool((summary["stalls"]["per_min"] or 0) <= acc["max_stalls_per_min"])},
        {"metric": "HTTP disconnections", "target": f"<= {acc['max_disconnects']:g}", "measured": st["disconnects"],
         "pass": bool(st["disconnects"] <= acc["max_disconnects"])},
        {"metric": "Parser resynchronisations", "target": f"<= {acc['max_resyncs']:g}", "measured": st["resyncs"],
         "pass": bool(st["resyncs"] <= acc["max_resyncs"])},
        {"metric": "Processing FPS", "target": f">= {acc['min_processing_fps']:g}", "measured": summary["processing_fps"],
         "pass": bool(processing_fps >= acc["min_processing_fps"])},
        {"metric": "No queue growth (reader buffer peak <= 4 x largest frame + 64 KB)", "target": "bounded",
         "measured": f"{st['buffer_peak_bytes']} B ({summary['reader_buffer']['peak_vs_largest_frame']} x largest frame)",
         "pass": bool(buffer_ok)},
    ]
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    p = print
    d, s = summary["deliveries"], summary["stalls"]
    p("\n========================= STREAM CHECK SUMMARY =========================")
    p(f"URL / settings      : {args.url}   {settings}")
    p(f"Device              : {args.device or '(not set in config)'}")
    mism = [k for k, v in args.settings_check.items() if not v["match"]]
    if args.settings_check:
        p(f"Settings check      : {'all match config' if not mism else 'MISMATCH: ' + ', '.join(mism)}")
    js = summary["jpeg_stream"]
    p(f"JPEG stream         : header size {js['sof_size']}, estimated quality (IJG scale) {js['estimated_quality_ijg']}"
      f"  (IP Webcam reports quality {settings.get('quality')})")
    p(f"Python switch int.  : {sys.getswitchinterval():.4f} s")
    p(f"Run                 : {summary['resolution']}, {summary['duration_s']} s, load {args.load_ms:.0f} ms, "
      f"display {'on' if not args.no_display else 'off'}"
      + (f" (preview {args.preview_width or 'full'}px, "
         + (f"max {args.display_fps:g} fps)" if args.display_fps > 0 else "every frame)") if not args.no_display else ""))
    p(f"Frames              : received {summary['frames_received']}  processed {len(rows)}  "
      f"displayed {frames_shown}  skipped {skipped}")
    p(f"  skipped because   : same delivery {skip_same}  |  arrived while loop busy {skip_busy}"
      + (f"  |  unclassified {skip_unknown}" if skip_unknown else ""))
    p(f"Received FPS        : {summary['received_fps']}    Processing FPS: {summary['processing_fps']}")
    p(f"Data                : {summary['mean_frame_kb']} KB/frame, {summary['bitrate_mbit_s']} Mbit/s")
    p("-- timing below uses READ-BATCH timestamps (time this program read the data) --")
    p(f"Read batches        : {summary['read_batches']['frames_sharing_a_read_pct']}% of frames shared a read "
      f"(max {summary['read_batches']['max_frames_in_one_read']} in one read)")
    p(f"Frame gaps          : {stats_line(frame_gaps)}")
    p(f"Deliveries          : {d['count']} ({d['per_second']}/s), frames per delivery mean {d['frames_per_delivery_mean']}, "
      f"max {d['frames_per_delivery_max']}, sizes {size_hist}")
    p(f"Delivery interval   : {stats_line(delivery_interval)}")
    p(f"Stalls (>{args.stall_ms:.0f} ms)    : {s['count']} ({s['per_min']}/min), {s['total_s']} s = {s['pct_of_time']}% of time"
      + (f", longest {s['longest_ms']}" if s["count"] else ""))
    if socket:
        p(f"Socket reads        : {socket['reads']} ({socket['reads_per_s']}/s), {socket['mean_bytes_per_read']} bytes/read")
        p(f"Read gaps           : {stats_line(r_gaps)}")
        p(f"Data silence        : >100 ms: {socket['quiet_over_100ms']['count']} ({socket['quiet_over_100ms']['total_s']} s)"
          f"   >{args.stall_ms:.0f} ms: {socket['quiet_over_stall_ms']['count']} ({socket['quiet_over_stall_ms']['total_s']} s)")
        p(f"Reader parse time   : {stats_line([r[5] for r in read_rows])} per read, total {socket['parse_total_s']} s")
    if xfer:
        p(f"Frame transfer      : {stats_line(xfer)}  (first -> last byte; link busy ~{link_busy_pct}% of the time)")
    cn = summary["connection"]
    p(f"Connection          : disconnects {st['disconnects']}, connect attempts {cn['connect_attempts']} "
      f"(failed {cn['failed_connect_attempts']}), partial parts dropped {cn['partial_parts_dropped']}, "
      f"downtime {cn['downtime_s']} s, last error {st['last_error']}")
    rb = summary["reader_buffer"]
    p(f"Reader buffer peak  : {rb['peak_bytes']} bytes = {rb['peak_vs_largest_frame']} x largest frame")
    rs = summary["resources"]
    p(f"Process resources   : CPU {rs['cpu_pct_of_one_core']}% of one core, peak memory {rs['peak_memory_mb']} MB")
    pr = summary["parser"]
    lf = summary["lost_frames"]
    p(f"Parts               : {pr['parts_total']} frame candidates, {pr['parts_rejected']} rejected "
      f"({lf['rejected_parts_rate_pct']}%)")
    p(f"  between processed : {lf['rejected_parts_between_processed_frames']} rejected candidates fell between "
      f"processed frames; {lf['processed_frames_preceded_by_rejects']} processed frames had >= 1 of them "
      f"since the previous processed frame")
    p(f"Parser              : mode {pr['parse_mode']}, by length {pr['frames_by_length']}, by delimiter "
      f"{pr['frames_by_delimiter']}, by markers {pr['frames_by_markers']}, BAD {pr['bad_frames']} "
      f"{pr['bad_frame_reasons'] or ''}, length mismatches {pr['length_mismatches']}, resyncs {pr['resyncs']}")
    p(f"Decode              : {stats_line(col('decode_ms'))}")
    if shown_rows:
        p(f"Preview / imshow    : {stats_line([r['preview_ms'] for r in shown_rows])}  /  "
          f"{stats_line([r['imshow_ms'] for r in shown_rows])}")
        p(f"waitKey             : {stats_line([r['waitkey_ms'] for r in shown_rows])}")
    p(f"Frame age (laptop)  : {stats_line(col('age_at_end_ms'))}   <- NOT end-to-end latency")
    if args.latency:
        if lat:
            p(f"Latency scene->arr. : {stats_line(lat_arr)}")
            p(f"Latency scene->end  : {stats_line(lat_end)}   ({len(lat)} samples)")
        else:
            p("Latency             : clock never read - fill more of the phone view with the CLOCK window")
    p(f"Main-loop time ({loop_wall:.1f} s):")
    for k in BUDGET_KEYS + ["other"]:
        if budget_ms[k] > 0 or k in ("idle_wait", "decode"):
            p(f"   {k:<13}{budget_ms[k] / 1000:8.2f} s  {budget_pct[k]:5.1f} %")

    p("\nAcceptance criteria (config 'acceptance'):")
    for c in summary["acceptance"]:
        p(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['metric']}: target {c['target']}, measured {c['measured']}")
    overall = all(c["pass"] for c in summary["acceptance"])
    long_enough = args.seconds >= 300
    label = ("PASS" if overall else "FAIL") if long_enough else \
        ("NOT AN ACCEPTANCE RUN (shorter than 300 s)" + ("" if overall else " - and criteria failed"))
    p(f"  OVERALL: {label}")
    if not lat:
        p("  [ -- ] End-to-end latency not measured (only --latency measures it; frame age is laptop side only)")
    summary["acceptance_overall"] = overall
    summary["acceptance_run_long_enough"] = long_enough
    summary["acceptance_label"] = label
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    write_report(os.path.join(run_dir, "report.md"), args, summary, settings, frame_gaps, delivery_interval,
                 col("decode_ms"), col("age_at_end_ms"), lat_end)
    if st["bad_frames"]:
        p(f"  malformed frames saved to {os.path.join(run_dir, 'bad_frames')} (see *_report.txt)")
        for b in bad_list[:10]:
            p(f"    t={b['t_s']} s  {b['detail']}  nearest stall {b['nearest_stall_s']} s away")
    p(f"\nSaved: {run_dir}  (report.md = filled validation report)")


def write_report(path, args, sm, settings, frame_gaps, delivery_interval, decode, age, lat_end):
    """Validation report: measured values filled in, environment fields left for the tester."""
    def trio(v):
        return f"{pct(v, 50):.1f} / {pct(v, 95):.1f} / {max(v):.1f}" if len(v) else "n/a"
    acc_rows = "\n".join(f"| {c['metric']} | {c['target']} | {c['measured']} | {'PASS' if c['pass'] else 'FAIL'} |"
                         for c in sm["acceptance"])
    set_rows = "\n".join(f"| {k} | {v['expected']} | {v['reported']} | {'yes' if v['match'] else 'NO'} |"
                         for k, v in sm["settings_check"].items()) or "| (no expected settings in config) | | | |"
    c, pr, lf, d, st = sm["connection"], sm["parser"], sm["lost_frames"], sm["deliveries"], sm["stalls"]
    sock = sm.get("socket") or {}
    lines = f"""# SUPRA video acquisition - validation report

Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}  |  run folder: `{os.path.dirname(path)}`

## 1. Test setup
| Item | Value |
|---|---|
| Reference device | {sm['device'] or '____'} |
| Stream URL | {sm['url']} |
| Test length | {sm['duration_s']} s (acceptance runs: 300 s) |
| Preview window | {'on' if sm['options']['display'] else 'off'} |
| Simulated processing load | {sm['options']['load_ms']} ms |
| Frame size in JPEG header | {sm['jpeg_stream']['sof_size']} |
| Estimated JPEG quality (IJG scale) | {sm['jpeg_stream']['estimated_quality_ijg']} (IP Webcam reports {settings.get('quality')}) |

Fill in by hand:
| Item | Value |
|---|---|
| Wi-Fi network / router, band (2.4 or 5 GHz) | ____ |
| Phone-to-router distance, obstacles | ____ |
| Phone charging? screen on? battery % / temperature | ____ |
| IP Webcam version; selected quality in the app | ____ |
| Scene and lighting | ____ |
| Other heavy network users at the time | ____ |

### IP Webcam settings: expected (config) vs reported by the phone
| Setting | Expected | Reported | Match |
|---|---|---|---|
{set_rows}

## 2. Acceptance criteria
| Metric | Target | Measured | Result |
|---|---|---|---|
{acc_rows}

**Overall: {sm.get('acceptance_label')}**

## 3. Required measurements
| Measurement | Value |
|---|---|
| Received FPS / processing FPS | {sm['received_fps']} / {sm['processing_fps']} |
| Frame gap median / p95 / max (ms) | {trio(frame_gaps)} |
| Delivery interval median / p95 / max (ms) | {trio(delivery_interval)} |
| Valid frames received | {sm['frames_received']} |
| Malformed frame candidates (rejected) | {pr['parts_rejected']} {pr['bad_frame_reasons'] or ''} |
| Partial parts dropped at disconnection | {c['partial_parts_dropped']} |
| Valid frames skipped: same delivery / while busy | {sm['skipped_same_delivery']} / {sm['skipped_while_busy']} |
| Stalls > {sm['options']['stall_ms']:.0f} ms (count, per min, total s) | {st['count']}, {st['per_min']}, {st['total_s']} |
| Network data silence > {sm['options']['stall_ms']:.0f} ms (count, total s) | {(sock.get('quiet_over_stall_ms') or {}).get('count')}, {(sock.get('quiet_over_stall_ms') or {}).get('total_s')} |
| HTTP disconnections / connect attempts (failed) | {c['disconnects']} / {c['connect_attempts']} ({c['failed_connect_attempts']}) |
| Parser resyncs / length mismatches | {pr['resyncs']} / {pr['length_mismatches']} |
| Decode time median / p95 (ms) | {pct(decode, 50):.1f} / {pct(decode, 95):.1f} |
| Frame age median / p95 (ms) - laptop side only | {pct(age, 50):.1f} / {pct(age, 95):.1f} |
| End-to-end latency median / p95 (ms) | {f"{pct(lat_end, 50):.1f} / {pct(lat_end, 95):.1f}" if len(lat_end) else 'not measured (needs --latency)'} |
| Average JPEG size / approx. bitrate | {sm['mean_frame_kb']} KB / {sm['bitrate_mbit_s']} Mbit/s |
| Deliveries per s, frames per delivery (mean, max) | {d['per_second']}, {d['frames_per_delivery_mean']}, {d['frames_per_delivery_max']} |
| Frame transfer median / p95 / max (ms), link busy | {(sm.get('frame_transfer_ms') or {}).get('median')} / {(sm.get('frame_transfer_ms') or {}).get('p95')} / {(sm.get('frame_transfer_ms') or {}).get('max')}, {(sm.get('frame_transfer_ms') or {}).get('link_busy_pct')} % |
| Reader buffer peak | {sm['reader_buffer']['peak_bytes']} B ({sm['reader_buffer']['peak_vs_largest_frame']} x largest frame) |
| Process CPU / peak memory | {sm['resources']['cpu_pct_of_one_core']} % of one core / {sm['resources']['peak_memory_mb']} MB |

## 4. Events
- Malformed frames: {', '.join(f"t={b['t_s']} s ({b['detail']})" for b in sm['bad_frame_events']) or 'none'}
- Connection events: {', '.join(f"t={e['t_s']} s {e['event']}" for e in c['events'] if e['event'] != 'bad_frame') or 'none'}
- Longest stalls (ms): {st['longest_ms'] or 'none'}

## 5. Metric definitions
- **Valid frame**: a multipart part whose payload starts with FF D8 and ends with FF D9.
- **Malformed candidate**: a part extracted by Content-Length that fails that check; never published, counted.
- **Partial part dropped**: a part (header complete or JPEG data started) cut off by a disconnection.
- **Resync**: bytes discarded between parts (junk, damaged boundary, buffer limit); not counted as frames.
- **Skipped (same delivery)**: valid frame replaced by a newer frame read within {sm['options']['burst_ms']:.0f} ms - could never be processed.
- **Skipped (while busy)**: valid frame replaced while the processing loop was still busy.
- **Stall**: gap between frame deliveries longer than {sm['options']['stall_ms']:.0f} ms.
- **Network data silence**: gap between socket reads (any bytes) longer than {sm['options']['stall_ms']:.0f} ms.
- **Timestamps** are the time the laptop's socket read returned, not camera capture time. Frames completed by
  one read share a timestamp. **Frame age** (arrival -> processed/displayed) excludes camera, phone and Wi-Fi time
  and is NOT end-to-end latency; only the --latency clock test measures that.

## 6. Notes / conclusions (tester)
____
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(lines)


if __name__ == "__main__":
    mp.freeze_support()     # needed on Windows for the optional CLOCK process
    main()

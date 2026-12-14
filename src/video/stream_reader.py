"""
SUPRA - src/video/stream_reader.py
==================================

Low-latency MJPEG stream reader for the Phase 2 phone camera (IP Webcam).

Design
------
* A dedicated background thread reads the HTTP multipart MJPEG stream and cuts
  it into complete JPEG frames.
* Only the NEWEST valid frame is kept ("latest-frame buffer"). Older frames are
  overwritten, never queued, so a slow consumer always gets the most recent image.
* Frames are handed over as raw JPEG bytes (FramePacket). The consumer decodes
  them (decode_jpeg), so overwritten frames are never decoded and the original
  bytes can be saved unchanged.

How frames are extracted (in order of preference)
-------------------------------------------------
1. "length"    : the multipart part header gives Content-Length -> exactly that
                 many bytes are taken. Cannot be cut short by FF D9 bytes that
                 happen to appear inside JPEG metadata.
2. "delimiter" : no usable Content-Length -> the part ends at the next multipart
                 boundary; the JPEG is trimmed to its first SOI and LAST EOI.
3. "markers"   : the response has no multipart boundary at all -> legacy scan
                 from SOI (FF D8) to the first EOI (FF D9).
Every extracted frame is checked (starts with FF D8, ends with FF D9). Frames
that fail are NOT published, are counted in stats()["bad_frames"], and the first
few can be saved to disk for inspection (bad_frame_dir).

Timestamps - read-batch times, not true per-frame arrival times
---------------------------------------------------------------
The thread reads the socket in chunks. All frames completed by ONE read get the
SAME timestamp: the moment that read returned. Each history entry therefore also
records frames_in_read. Consequences:
  * a timestamp is when THIS PROGRAM read the data, not when the frame reached
    the network card and not when the camera captured it;
  * frames that waited in the operating system's buffer (e.g. while this thread
    was not scheduled) appear to arrive together, with 0 ms gaps between them,
    and the gap before them absorbs the waiting time;
  * averages (frames per second) remain correct; individual gaps inside a batch
    do not represent real network timing.
None of these timestamps measure end-to-end (scene -> screen) latency.

Frame accounting
----------------
* seq        counts VALID frames only (unchanged meaning).
* part_index counts every extracted frame CANDIDATE that reaches validation
             (_accept): valid frames and frames rejected as malformed (no SOI/EOI,
             too short), across reconnections. A jump in part_index larger than the
             jump in seq means rejected frames were lost in between, so downstream
             tracking can tell "frame lost" from "frame skipped by the latest-frame
             policy". NOT counted: bytes discarded before a candidate exists - junk
             between parts, an over-long part header that is skipped, or a buffer
             cleared after max_buffer_bytes without a complete part. Those events
             are counted in stats()["resyncs"], not in part_index.
* partial_parts_dropped: the connection ended while a part was only partly
             received; those bytes are discarded (never published) and counted here.
* connect_attempts: every attempt to open the stream (first connection and
             every reconnection attempt, successful or not).
* buffer_peak_bytes: the largest amount of unparsed data held at once. It stays
             near one frame plus headers; it is evidence that no queue builds up.
* length_mismatches: a Content-Length payload failed validation AND the bytes before
             the next boundary were not just CR/LF/'-' -> the declared length did not
             match the data. Checked when the next boundary is actually found, so it
             works even when that boundary arrives in a later socket read. Stray bytes
             after a VALID frame are counted as resyncs instead.

Diagnostics (read-only; they never change which frames are accepted)
---------------------------------------------------------------------
* read_log()  : one entry per socket read - when it returned, bytes, time spent
                waiting inside the read, time spent parsing, frames completed.
* frame_log() : one entry per valid frame - read time of its FIRST byte and of its
                LAST byte (= how long the frame took to arrive), offsets, size.
* Malformed frames (if bad_frame_dir is set): the payload, the part header, the
  following `diag_tail_bytes` bytes (collected from later reads if necessary)
  and a text report with offsets, JPEG structure, markers and an interpretation.

Dependencies: Python standard library only. decode_jpeg() additionally uses
OpenCV and NumPy, imported only when called.
"""

from __future__ import annotations

import base64
import collections
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

__all__ = ["FramePacket", "StreamReader", "StreamState", "decode_jpeg"]

logger = logging.getLogger("supra.video.stream_reader")

_SOI = b"\xff\xd8"   # JPEG start-of-image marker
_EOI = b"\xff\xd9"   # JPEG end-of-image marker
_HEADER_LIMIT = 8192 # a multipart part header longer than this is treated as garbage


class StreamState:
    """Connection states reported by StreamReader.state."""
    IDLE = "IDLE"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    RECONNECTING = "RECONNECTING"
    STOPPED = "STOPPED"


@dataclass(frozen=True)
class FramePacket:
    """One complete, validated JPEG frame."""
    jpeg: bytes              # original JPEG bytes, unchanged
    seq: int                 # 1, 2, 3 ... every VALID frame received (incl. overwritten ones)
    arrival_time: float      # time.time() when the socket read that completed it returned
    arrival_mono: float      # time.perf_counter() at the same moment (for intervals)
    size_bytes: int
    frames_in_read: int = 1  # how many frames that same read completed (they share the timestamp)
    index_in_read: int = 0   # position of this frame inside that read batch (0 = first)
    part_index: int = 0      # candidate number: valid + rejected frames that reached validation; 0 = unknown


class StreamReader:
    """Background MJPEG reader that keeps only the latest frame.

    Parameters
    ----------
    url : full stream URL, e.g. "http://10.200.2.162:8080/video".
    connect_timeout : seconds to wait for the phone to accept the connection.
    read_timeout : seconds without ANY data before the stream is treated as dead
        and reconnected; also bounds how long stop() may wait.
    reconnect_delay, max_reconnect_delay : first wait before reconnecting, doubled
        after each failure up to the maximum.
    username, password : only if a login is enabled in IP Webcam.
    history_size : number of recent arrival entries kept (one per valid frame).
    max_buffer_bytes : safety limit for unparsable data and for Content-Length.
    bad_frame_dir : if set, the first `max_bad_saved` malformed frames are saved
        there (.bin + .txt with the reason) for inspection.

    arrival_history() entries:
        (arrival_time, arrival_mono, seq, size_bytes, frames_in_read)
    """

    def __init__(self, url: str, connect_timeout: float = 5.0, read_timeout: float = 3.0,
                 reconnect_delay: float = 1.0, max_reconnect_delay: float = 10.0,
                 username: Optional[str] = None, password: Optional[str] = None,
                 history_size: int = 6000, max_buffer_bytes: int = 8_000_000,
                 bad_frame_dir: Optional[str] = None, max_bad_saved: int = 5,
                 diag_tail_bytes: int = 512, log_size: int = 20000) -> None:
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError(f"URL must start with http:// or https:// (got {url!r})")
        self.url = url
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_delay = max_reconnect_delay
        self.max_buffer_bytes = max_buffer_bytes
        self.bad_frame_dir = bad_frame_dir
        self.max_bad_saved = max_bad_saved
        self.diag_tail_bytes = diag_tail_bytes
        self._auth_header = None
        if username is not None:
            token = base64.b64encode(f"{username}:{password or ''}".encode("utf-8")).decode("ascii")
            self._auth_header = "Basic " + token

        self._lock = threading.Lock()
        self._new_frame = threading.Condition(self._lock)
        self._latest: Optional[FramePacket] = None
        self._seq = 0
        self._bytes_total = 0
        self._history: Deque[Tuple[float, float, int, int, int]] = collections.deque(maxlen=history_size)
        self._events: Deque[Tuple[float, str, str]] = collections.deque(maxlen=1000)
        self._state = StreamState.IDLE
        self._connects = 0
        self._disconnects = 0
        self._last_error: Optional[str] = None
        self._parse_mode = "unknown"
        self._counts = collections.Counter()    # frames_by_*, bad_*, resyncs, reads ...
        self._bad_saved = 0
        # diagnosticsd, read mono)
        self._diag_pending: List[dict] = []      # malformed frames still waiting for following bytes
        self._read_index = 0
        self._read_log: Deque[tuple] = collections.deque(maxlen=log_size)
        self._frame_log: Deque[tuple] = collections.deque(maxlen=log_size)
        self._parse_ms_total = 0.0
        self._parse_ms_max = 0.0
        self._pending_frame_times: List[tuple] = []
        self._conn_bytes = 0                     # bytes received on the current connection
        self._read_marks: Deque[Tuple[int, float]] = collections.deque(maxlen=4096)  # (conn_bytes after rea
        self._parts_total = 0                    # frame candidates that reached _accept() (P1)
        self._parts_rejected = 0                 # of those, rejected as malformed
        self._last_part_index = 0                # part_index of the candidate just validated
        self._connect_attempts = 0
        self._partial_dropped = 0
        self._buffer_peak = 0
        self._timeout_warned = False
        self._expect_boundary = False            # last Content-Length payload was rejected (P3)
        self._gap_counted = False                # junk in the current gap already counted

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._response = None

    # ------------------------------------------------------------------ public API
    def start(self) -> "StreamReader":
        """Start the background thread (does not block)."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("StreamReader is already running")
        self._stop.clear()
        self._set_state(StreamState.CONNECTING)
        self._thread = threading.Thread(target=self._run, name="StreamReader", daemon=True)
        self._thread.start()
        logger.info("Stream reader started for %s", self.url)
        return self

    def stop(self, timeout: Optional[float] = None) -> bool:
        """Stop the thread and close the connection. True if the thread ended in time."""
        self._stop.set()
        resp = self._response
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        with self._lock:
            self._new_frame.notify_all()
        finished = True
        if self._thread is not None:
            self._thread.join(timeout if timeout is not None else self.read_timeout + 1.0)
            finished = not self._thread.is_alive()
            if not finished:
                logger.warning("Reader thread did not stop within the timeout (daemon thread, ends with the program)")
        self._set_state(StreamState.STOPPED)
        logger.info("Stream reader stopped (%d valid frames, %d bad)", self._seq, self._counts["bad_frames"])
        return finished

    def get_latest(self, newer_than: int = 0, timeout: Optional[float] = None) -> Optional[FramePacket]:
        """Newest valid frame with seq > newer_than, or None.

        timeout None -> return immediately; > 0 -> wait up to that many seconds.
        Thread-safe; the returned packet is immutable.
        """
        with self._lock:
            if timeout is not None and timeout > 0:
                deadline = time.monotonic() + timeout
                while (self._latest is None or self._latest.seq <= newer_than) and not self._stop.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._new_frame.wait(remaining)
            packet = self._latest
        if packet is None or packet.seq <= newer_than:
            return None
        return packet

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def is_connected(self) -> bool:
        return self.state == StreamState.CONNECTED

    def stats(self) -> dict:
        """Snapshot of counters (thread-safe)."""
        with self._lock:
            c = dict(self._counts)
            return {
                "state": self._state,
                "frames_received": self._seq,
                "bytes_received": self._bytes_total,
                "connects": self._connects,
                "disconnects": self._disconnects,
                "last_error": self._last_error,
                "parse_mode": self._parse_mode,
                "socket_reads": c.get("reads", 0),
                "frames_by_length": c.get("frames_by_length", 0),
                "frames_by_delimiter": c.get("frames_by_delimiter", 0),
                "frames_by_markers": c.get("frames_by_markers", 0),
                "bad_frames": c.get("bad_frames", 0),
                "bad_frame_reasons": {k[4:]: v for k, v in c.items() if k.startswith("bad:")},
                "length_mismatches": c.get("length_mismatches", 0),
                "resyncs": c.get("resyncs", 0),
                "parse_ms_total": round(self._parse_ms_total, 1),
                "parse_ms_max": round(self._parse_ms_max, 2),
                "bad_frames_saved": self._bad_saved,
                "parts_total": self._parts_total,
                "parts_rejected": self._parts_rejected,
                "partial_parts_dropped": self._partial_dropped,
                "connect_attempts": self._connect_attempts,
                "buffer_peak_bytes": self._buffer_peak,
            }

    def arrival_history(self) -> List[Tuple[float, float, int, int, int]]:
        """Recent arrivals: (arrival_time, arrival_mono, seq, size_bytes, frames_in_read)."""
        with self._lock:
            return list(self._history)

    def read_log(self) -> List[tuple]:
        """Socket reads: (index, read_time, read_mono, bytes, blocked_ms, parse_ms, frames_completed).
        blocked_ms = time spent inside read1() waiting for data; parse_ms = extraction time."""
        with self._lock:
            return list(self._read_log)

    def frame_log(self) -> List[tuple]:
        """Valid frames: (seq, first_byte_mono, last_byte_mono, size_bytes, conn_offset).
        first/last_byte_mono = time of the socket read that delivered the frame's first / last byte.
        Their difference is how long the frame took to arrive (read granularity)."""
        with self._lock:
            return list(self._frame_log)

    def events(self) -> List[Tuple[float, str, str]]:
        """Connection log: (time.time(), event, detail)."""
        with self._lock:
            return list(self._events)

    def __enter__(self) -> "StreamReader":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------ connection
    def _set_state(self, state: str) -> None:
        with self._lock:
            self._state = state

    def _event(self, kind: str, detail: str = "") -> None:
        with self._lock:
            self._events.append((time.time(), kind, detail))

    def _count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._counts[key] += n

    def _open(self):
        with self._lock:
            self._connect_attempts += 1
        request = urllib.request.Request(self.url, headers={"User-Agent": "SUPRA-StreamReader/1.1"})
        if self._auth_header:
            request.add_header("Authorization", self._auth_header)
        resp = urllib.request.urlopen(request, timeout=self.connect_timeout)
        try:
            resp.fp.raw._sock.settimeout(self.read_timeout)
        except AttributeError:
            if not self._timeout_warned:     # private attribute changed in this Python version
                logger.warning("Could not set read_timeout on the socket; connect_timeout (%.1f s) "
                               "applies to reads instead", self.connect_timeout)
                self._timeout_warned = True
        return resp

    def _run(self) -> None:
        delay = self.reconnect_delay
        first_attempt = True
        while not self._stop.is_set():
            try:
                resp = self._open()
                self._response = resp
                with self._lock:
                    self._connects += 1
                    self._state = StreamState.CONNECTED
                self._event("connected")
                logger.info("Connected to %s", self.url)
                delay = self.reconnect_delay
                first_attempt = False
                self._read_stream(resp)
            except urllib.error.HTTPError as exc:
                self._handle_failure(f"HTTP {exc.code} {exc.reason}", first_attempt)
                if exc.code in (401, 403):
                    logger.error("Access denied - set username/password if IP Webcam has a login")
            except Exception as exc:
                if self._stop.is_set():
                    break
                self._handle_failure(f"{type(exc).__name__}: {exc}", first_attempt)
            finally:
                self._flush_diag("the connection ended before all following bytes arrived")
                resp, self._response = self._response, None
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
            if self._stop.is_set():
                break
            first_attempt = False
            self._stop.wait(delay)
            delay = min(delay * 2, self.max_reconnect_delay)

    def _handle_failure(self, message: str, first_attempt: bool) -> None:
        with self._lock:
            was_connected = self._state == StreamState.CONNECTED
            self._last_error = message
            if was_connected:
                self._disconnects += 1
            self._state = StreamState.RECONNECTING
        if was_connected:
            self._event("disconnected", message)
            logger.warning("Stream lost: %s - reconnecting", message)
        else:
            self._event("connect_failed", message)
            (logger.error if first_attempt else logger.info)("Cannot connect to %s: %s - retrying", self.url, message)

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def _boundary_token(content_type: str) -> Optional[bytes]:
        """Boundary from the Content-Type header, without leading dashes or quotes."""
        m = re.search(r'boundary\s*=\s*"?([^";,\s]+)"?', content_type, re.IGNORECASE)
        if not m:
            return None
        token = m.group(1).lstrip("-")
        return token.encode("latin-1") if token else None

    def _read_stream(self, resp) -> None:
        ctype = resp.headers.get("Content-Type", "")
        token = self._boundary_token(ctype) if "multipart" in ctype.lower() else None
        with self._lock:
            self._parse_mode = "multipart" if token else "markers"
        if token:
            logger.info("Multipart stream, boundary %r: using Content-Length with delimiter fallback",
                        token.decode("latin-1"))
        else:
            logger.warning("No multipart boundary in Content-Type %r - falling back to JPEG marker scan", ctype)

        buf = bytearray()
        self._conn_bytes = 0
        self._read_marks.clear()
        self._expect_boundary = False
        self._gap_counted = False
        try:
            self._read_loop(resp, buf, token)
        finally:
            # A part that was only partly received when the connection ended is lost: count it.
            if not self._stop.is_set() and self._has_started_part(buf, token):
                with self._lock:
                    self._partial_dropped += 1
                self._event("partial_part_dropped", f"{len(buf)} unparsed bytes at connection end")
                logger.warning("Connection ended with %d bytes of an incomplete part - dropped", len(buf))

    @staticmethod
    def _has_started_part(buf: bytearray, token: Optional[bytes]) -> bool:
        """True if buf holds the beginning of a frame: a complete part header, or JPEG data.
        A bare boundary line (no header yet) is not counted as a lost frame."""
        if _SOI in buf:
            return True
        if token:
            pos = buf.find(token)
            return pos != -1 and buf.find(b"\r\n\r\n", pos) != -1
        return False

    def _read_loop(self, resp, buf: bytearray, token: Optional[bytes]) -> None:
        while not self._stop.is_set():
            t_req = time.perf_counter()
            chunk = resp.read1(65536)       # returns as soon as some data is available
            t_got = time.perf_counter()
            w_got = time.time()             # wall clock taken at the same moment (P2)
            if not chunk:
                raise ConnectionError("stream closed by the phone")
            buf += chunk
            self._conn_bytes += len(chunk)
            if len(buf) > self._buffer_peak:
                self._buffer_peak = len(buf)    # single writer; read by stats() as an int
            self._read_marks.append((self._conn_bytes, t_got))
            if self._diag_pending:
                self._feed_diag(chunk)     # bytes that follow an earlier malformed frame
            with self._lock:
                self._bytes_total += len(chunk)
                self._counts["reads"] += 1
            frames = self._extract_multipart(buf, token) if token else self._extract_markers(buf)
            if len(buf) > self.max_buffer_bytes:
                logger.warning("%d bytes without a complete frame - clearing buffer", len(buf))
                self._count("resyncs")
                buf.clear()
            t_parsed = time.perf_counter()
            if frames:
                self._publish(frames, t_got, w_got)
            parse_ms = (t_parsed - t_got) * 1000
            with self._lock:
                self._read_index += 1
                self._read_log.append((self._read_index, w_got, t_got, len(chunk),
                                       round((t_got - t_req) * 1000, 3), round(parse_ms, 3), len(frames)))
                self._parse_ms_total += parse_ms
                self._parse_ms_max = max(self._parse_ms_max, parse_ms)

    def _extract_multipart(self, buf: bytearray, token: bytes) -> List[Tuple[bytes, int]]:
        """Remove every complete part from buf; return (valid JPEG, part_index) in order."""
        out: List[Tuple[bytes, int]] = []
        while True:
            pos = buf.find(token)
            if pos == -1:
                keep = len(token) + 8               # a boundary may be split across reads
                if len(buf) > keep:
                    if buf[: len(buf) - keep].strip(b"\r\n-"):
                        self._gap_junk()            # unexpected bytes outside any part
                    del buf[: len(buf) - keep]
                break
            if buf[:pos].strip(b"\r\n-"):
                self._gap_junk()                    # junk before the boundary
            self._expect_boundary = False
            self._gap_counted = False               # next gap between parts starts fresh
            del buf[:pos]                           # buf now starts with the boundary token
            hdr_end = buf.find(b"\r\n\r\n", len(token))
            if hdr_end == -1:
                if len(buf) > _HEADER_LIMIT:        # no header end in sight: skip this token
                    self._count("resyncs")
                    del buf[: len(token)]
                    continue
                break                               # wait for more data
            if hdr_end > _HEADER_LIMIT:
                self._count("resyncs")
                del buf[: len(token)]
                continue
            header = bytes(buf[len(token):hdr_end]).decode("latin-1", "replace")
            body = hdr_end + 4
            if header.startswith("--"):            # closing boundary "--token--"
                del buf[:body]
                continue
            m = re.search(r"content-length\s*:\s*(\d+)", header, re.IGNORECASE)
            length = int(m.group(1)) if m else None

            base = self._conn_bytes - len(buf)     # connection offset of buf[0] (the boundary token)
            if length is not None and 0 < length <= self.max_buffer_bytes:
                if len(buf) < body + length:
                    break                           # wait for the rest of this frame
                payload = bytes(buf[body:body + length])
                del buf[:body + length]
                diag = {"token": token, "header_off": base, "body_off": base + body, "declared": length,
                        "after": bytes(buf[: self.diag_tail_bytes])}
                good = self._accept(payload, "length", header, diag)
                # P3: if this payload was rejected and anything other than CR/LF/'-' precedes the
                # next boundary, the declared length was wrong (checked when the boundary is found).
                self._expect_boundary = good is None
            else:
                nxt = buf.find(token, body)
                if nxt == -1:
                    break                           # wait for the next boundary
                part = bytes(buf[body:nxt])
                del buf[:nxt]
                s, e = part.find(_SOI), part.rfind(_EOI)   # LAST EOI: metadata cannot cut it short
                payload = part[s:e + 2] if s != -1 and e > s else part
                diag = {"token": token, "header_off": base, "body_off": base + body, "declared": None,
                        "after": bytes(buf[: self.diag_tail_bytes])}
                good = self._accept(payload, "delimiter", header, diag)
            if good is not None:
                out.append((good, self._last_part_index))
                self._log_frame_bytes(base + body, len(good))
        return out

    def _extract_markers(self, buf: bytearray) -> List[Tuple[bytes, int]]:
        """Legacy fallback when there is no multipart boundary: SOI .. first EOI."""
        out: List[Tuple[bytes, int]] = []
        while True:
            start = buf.find(_SOI)
            if start == -1:
                del buf[: max(0, len(buf) - 1)]
                break
            end = buf.find(_EOI, start + 2)
            if end == -1:
                if start > 0:
                    del buf[:start]
                break
            payload = bytes(buf[start:end + 2])
            del buf[:end + 2]
            good = self._accept(payload, "markers", "")
            if good is not None:
                out.append((good, self._last_part_index))
                self._pending_frame_times.append((None, None, len(good), None))
        return out

    def _gap_junk(self) -> None:
        """Unexpected bytes between parts: a length mismatch if they follow a rejected
        Content-Length payload (wrong length leaves the JPEG without EOI), otherwise a resync."""
        if self._gap_counted:                   # same gap already counted (it spanned two reads)
            return
        self._gap_counted = True
        if self._expect_boundary:
            self._count("length_mismatches")
            self._expect_boundary = False
        else:
            self._count("resyncs")

    def _accept(self, payload: bytes, method: str, header: str, diag: Optional[dict] = None) -> Optional[bytes]:
        """Validate one extracted frame candidate. Returns it if valid, otherwise counts it and
        returns None. Every call gets a part number (P1); see 'Frame accounting'."""
        reason = None
        if len(payload) < 4:
            reason = "too_short"
        elif not payload.startswith(_SOI):
            reason = "no_start_marker"
        elif not payload.endswith(_EOI):
            reason = "no_end_marker"          # truncated, or Content-Length wrong
        with self._lock:                        # counters change together, under the lock
            self._parts_total += 1
            self._last_part_index = self._parts_total
            if reason is None:
                self._counts["frames_by_" + method] += 1
            else:
                self._parts_rejected += 1
                self._counts["bad_frames"] += 1
                self._counts["bad:" + reason] += 1
        if reason is None:
            return payload
        logger.warning("Malformed frame (%s, %s, %d bytes) - not used", reason, method, len(payload))
        self._event("bad_frame", f"{reason} via {method}, {len(payload)} bytes")
        self._save_bad(payload, reason, method, header, diag)
        return None

    def _save_bad(self, payload: bytes, reason: str, method: str, header: str, diag: Optional[dict]) -> None:
        """Save payload + header now; the report is written once the following bytes are in."""
        if not self.bad_frame_dir or self._bad_saved >= self.max_bad_saved:
            return
        try:
            os.makedirs(self.bad_frame_dir, exist_ok=True)
            with self._lock:                    # read by stats() under the lock
                self._bad_saved += 1
                number = self._bad_saved
            name = os.path.join(self.bad_frame_dir, f"bad_frame_{number:02d}")
            with open(name + "_payload.jpg.bin", "wb") as f:
                f.write(payload)
            with open(name + "_header.txt", "w", encoding="utf-8", newline="") as f:
                f.write(header)
        except OSError as exc:
            logger.warning("Could not save bad frame: %s", exc)
            return
        d = dict(diag or {})
        d.update(name=name, payload=payload, reason=reason, method=method, header=header,
                 wall=time.time(), after=bytearray(d.get("after", b"")))
        if len(d["after"]) >= self.diag_tail_bytes or not diag:
            self._write_diag(d, "")
        else:
            self._diag_pending.append(d)       # completed by _feed_diag from later reads

    def _feed_diag(self, chunk: bytes) -> None:
        still = []
        for d in self._diag_pending:
            need = self.diag_tail_bytes - len(d["after"])
            d["after"] += chunk[:need]
            if len(d["after"]) >= self.diag_tail_bytes:
                self._write_diag(d, "")
            else:
                still.append(d)
        self._diag_pending = still

    def _flush_diag(self, note: str) -> None:
        for d in self._diag_pending:
            self._write_diag(d, note)
        self._diag_pending = []

    def _write_diag(self, d: dict, note: str) -> None:
        try:
            after = bytes(d["after"])
            with open(d["name"] + "_following.bin", "wb") as f:
                f.write(after)
            with open(d["name"] + "_report.txt", "w", encoding="utf-8") as f:
                f.write(_diag_report(d, after, self.diag_tail_bytes, note))
            logger.info("Malformed-frame report written: %s_report.txt", d["name"])
        except OSError as exc:
            logger.warning("Could not write malformed-frame report: %s", exc)

    def _time_of_offset(self, offset: int) -> Optional[float]:
        """perf_counter time of the read that delivered connection byte `offset`."""
        found = None
        for end, t in reversed(self._read_marks):   # newest first: only a few reads per frame are visited
            if end > offset:
                found = t
            else:
                break
        return found

    def _log_frame_bytes(self, body_off: int, size: int) -> None:
        first = self._time_of_offset(body_off)
        last = self._time_of_offset(body_off + size - 1)
        self._pending_frame_times.append((first, last, size, body_off))

    def _publish(self, frames: List[Tuple[bytes, int]], read_mono: Optional[float] = None,
                 read_wall: Optional[float] = None) -> None:
        """All frames from one read share one timestamp; only the last becomes 'latest'."""
        now_wall = read_wall if read_wall is not None else time.time()
        now_mono = read_mono if read_mono is not None else time.perf_counter()
        n = len(frames)
        timings = self._pending_frame_times
        self._pending_frame_times = []
        with self._lock:
            for i, (jpeg, _part) in enumerate(frames):
                self._seq += 1
                self._history.append((now_wall, now_mono, self._seq, len(jpeg), n))
                if i < len(timings):
                    first, last, size, off = timings[i]
                    self._frame_log.append((self._seq, first, last, size, off))
            last, last_part = frames[-1]
            self._latest = FramePacket(last, self._seq, now_wall, now_mono, len(last), n, n - 1, last_part)
            self._new_frame.notify_all()


# ====================================================================== diagnostics helpers
_MARKER_NAMES = {0xD8: "SOI", 0xD9: "EOI", 0xDA: "SOS", 0xDB: "DQT", 0xC4: "DHT", 0xDD: "DRI",
                 0xFE: "COM", 0xC0: "SOF0", 0xC1: "SOF1", 0xC2: "SOF2"}


def _marker_name(m: int) -> str:
    if 0xE0 <= m <= 0xEF:
        return f"APP{m - 0xE0}"
    if 0xD0 <= m <= 0xD7:
        return f"RST{m - 0xD0}"
    return _MARKER_NAMES.get(m, f"FF{m:02X}")


def _jpeg_structure(data: bytes) -> List[str]:
    """Walk the JPEG header segments up to SOS, then describe the entropy-coded data."""
    lines = []
    if not data.startswith(_SOI):
        return ["  does not start with SOI (FF D8)"]
    lines.append("  offset 0: SOI")
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            lines.append(f"  offset {pos}: expected a marker, found byte {data[pos]:02X} - header walk stopped")
            return lines
        m = data[pos + 1]
        if m == 0xFF:                      # fill byte
            pos += 1
            continue
        seg_len = int.from_bytes(data[pos + 2:pos + 4], "big")
        lines.append(f"  offset {pos}: {_marker_name(m)} length {seg_len}")
        if m == 0xDA:                      # start of scan: entropy data follows the SOS header
            start = pos + 2 + seg_len
            ent = data[start:]
            rst = sum(ent.count(bytes([0xFF, r])) for r in range(0xD0, 0xD8))
            others = []
            i = ent.find(b"\xff")
            while i != -1 and i + 1 < len(ent) and len(others) < 20:
                nb = ent[i + 1]
                if nb not in (0x00, 0xFF) and not (0xD0 <= nb <= 0xD7):
                    others.append(f"{_marker_name(nb)}@{start + i}")
                i = ent.find(b"\xff", i + 1)
            lines.append(f"  entropy-coded data: offset {start} .. {len(data) - 1} ({len(ent)} bytes)")
            lines.append(f"  restart markers in entropy data: {rst}")
            lines.append(f"  other markers in entropy data: {others if others else 'none'}")
            lines.append(f"  payload ends with bytes: {data[-8:].hex(' ')}"
                         + ("  (ends with EOI)" if data.endswith(_EOI) else "  (NO EOI at end)"))
            return lines
        pos += 2 + seg_len
    lines.append(f"  header walk reached offset {pos} of {len(data)} without finding SOS")
    return lines


def _positions(data: bytes, pattern: bytes, limit: int = 10) -> List[int]:
    out, i = [], data.find(pattern)
    while i != -1 and len(out) < limit:
        out.append(i)
        i = data.find(pattern, i + 1)
    return out


def _hexdump(data: bytes, width: int = 16, limit: int = 256) -> str:
    rows = []
    for o in range(0, min(len(data), limit), width):
        part = data[o:o + width]
        txt = "".join(chr(b) if 32 <= b < 127 else "." for b in part)
        rows.append(f"  {o:5d}  {part.hex(' '):<{width * 3}}  {txt}")
    return "\n".join(rows)


def _diag_report(d: dict, after: bytes, requested: int, note: str) -> str:
    payload, token = d["payload"], d.get("token") or b""
    declared = d.get("declared")
    L = [f"SUPRA malformed-frame diagnostic: {os.path.basename(d['name'])}",
         f"recorded (time.time): {d['wall']:.3f}   ({time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(d['wall']))})",
         f"reason: {d['reason']}   extraction method: {d['method']}", ""]
    if "header_off" in d:
        L += ["Byte offsets (counted from the start of this HTTP connection):",
              f"  part boundary token at   {d['header_off']}",
              f"  payload starts at        {d['body_off']}",
              f"  payload ends before      {d['body_off'] + len(payload)}", ""]
    L += [f"Declared Content-Length: {declared if declared is not None else 'none (delimiter mode)'}",
          f"Extracted payload length: {len(payload)}"
          + (f"   (matches declared: {'yes' if declared == len(payload) else 'NO'})" if declared is not None else ""),
          f"Part header (raw): {d['header']!r}", "",
          "Payload JPEG structure:"] + _jpeg_structure(payload)
    eoi = _positions(payload, _EOI)
    L += [f"  FF D9 (EOI) anywhere in payload: {eoi if eoi else 'none'}",
          f"  FF D8 (SOI) anywhere in payload: {_positions(payload, _SOI)}", ""]

    status = "complete" if len(after) >= requested else f"INCOMPLETE - {note or 'more bytes not yet received'}"
    L += [f"Bytes FOLLOWING the declared payload: {len(after)} of {requested} requested ({status})"]
    if after:
        tok = _positions(after, token) if token else []
        L += [f"  boundary token at offsets: {tok if tok else 'none'}",
              f"  FF D9 (EOI) at offsets:    {_positions(after, _EOI) or 'none'}",
              f"  FF D8 (SOI) at offsets:    {_positions(after, _SOI) or 'none'}",
              "  first bytes:", _hexdump(after, limit=128)]
    L += ["", "Interpretation:"]
    if not after:
        L.append("  No following bytes were available, so the cause cannot be determined from this frame.")
    else:
        tok = _positions(after, token) if token else []
        first_tok = tok[0] if tok else None
        eoi_after = [e for e in _positions(after, _EOI) if first_tok is None or e < first_tok]
        lead = after[:first_tok].lstrip(b"\r\n-") if first_tok is not None else None
        if first_tok is not None and not lead:
            L.append(f"  The next multipart boundary starts {first_tok} bytes after the declared end (only CR/LF/'-' "
                     "in between). The declared Content-Length matched what was sent, so the SENDER transmitted "
                     "an incomplete JPEG (truncated before it was sent).")
        elif eoi_after:
            L.append(f"  An EOI appears {eoi_after[0]} bytes after the declared end, before the next boundary: the real "
                     f"JPEG is about {eoi_after[0] + 2} bytes longer than its Content-Length (length header too small).")
        elif first_tok is not None:
            L.append(f"  {first_tok} unexplained bytes (no EOI) lie between the declared end and the next boundary.")
        else:
            L.append("  No boundary within the captured bytes; capture more (diag_tail_bytes) to decide.")
    return "\n".join(L) + "\n"


def decode_jpeg(jpeg: bytes):
    """Decode JPEG bytes to a BGR image (numpy array). Returns None if undecodable."""
    import cv2
    import numpy as np
    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

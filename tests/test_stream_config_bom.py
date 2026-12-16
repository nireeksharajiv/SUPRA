"""Regression: config/stream_config.json may start with a UTF-8 BOM.

Windows PowerShell 5 (Set-Content / Out-File -Encoding UTF8) writes a byte-order
mark. Readers must accept it (encoding="utf-8-sig") and keep the values intact.
"""

import json
import os
import tempfile
import unittest

from supra_core.integration.runtime import SupraRuntime
from tools.capture_calibration import load_config

URL = "http://192.0.2.10:8080/video"   # documentation address (RFC 5737)


def write_config(directory, bom):
    path = os.path.join(directory, "stream_config.json")
    text = json.dumps({"stream_url": URL, "reader": {"read_timeout_s": 3.0}}, indent=2)
    with open(path, "wb") as f:
        f.write((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return path


class _Stop(Exception):
    pass


class StreamConfigBomTests(unittest.TestCase):

    def test_load_config_accepts_bom_and_plain(self):
        for bom in (True, False):
            with tempfile.TemporaryDirectory() as d:
                cfg = load_config(write_config(d, bom))
            self.assertEqual(cfg["stream_url"], URL, bom)
            self.assertEqual(cfg["reader"]["read_timeout_s"], 3.0, bom)

    def test_runtime_camera_start_reads_bom_config(self):
        for bom in (True, False):
            seen = []

            def factory(url):
                seen.append(url)
                raise _Stop("stop after the URL was read")   # no camera threads are started

            with tempfile.TemporaryDirectory() as d:
                rt = SupraRuntime(enable_imu=False, enable_camera=True,
                                  stream_config=write_config(d, bom), reader_factory=factory)
                try:
                    rt._start_camera()
                except _Stop:
                    pass
            self.assertEqual(seen, [URL], f"bom={bom}: the URL never reached the reader factory")


if __name__ == "__main__":
    unittest.main()

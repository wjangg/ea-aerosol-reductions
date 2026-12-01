"""Regression checks for skipping BPCH payloads while validating every record."""
import datetime
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mirae_bpch


def record(data):
    marker = struct.pack(">i", len(data))
    return marker + data + marker


class SelectedBPCHTest(unittest.TestCase):
    def test_read_selection_and_reject_corrupt_or_duplicate_records(self):
        key = ("BC-ANTH", 34)
        data = np.arange(94 * 192, dtype=">f4").reshape(1, 94, 192)
        grid = struct.pack(">20s2f2i", b"GRIMS", 1.875, 180 / 94, 0, 1)
        t0 = (datetime.date(2015, 1, 1) - datetime.date(1985, 1, 1)).days * 24

        def block(category, tracer):
            desc = struct.pack(">40si40s2d40s7i", category.encode().ljust(40), tracer, b"kg".ljust(40), t0, t0 + 31 * 24,
                               b"", 192, 94, 1, 1, 1, 1, data.nbytes + 8)
            return record(grid) + record(desc) + record(data.tobytes())

        preamble = record(b"CTM bin 02".ljust(40)) + record(b"test".ljust(80))
        required, unused = block(*key), block("unused", 1)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(mirae_bpch.DIAGNOSTICS, {key: ("kg", 1)}, clear=True):
            path = Path(tmp) / "monthly.bpch"
            path.write_bytes(preamble + unused + required)
            result, _ = mirae_bpch.read_selected(path, 2015, 1)
            np.testing.assert_array_equal(result[key], data)
            with self.assertRaisesRegex(ValueError, "metadata"):
                mirae_bpch.read_selected(path, 2015, 2)
            for invalid in (unused[:-1] + b"x", required, b""):
                with self.subTest(record_bytes=len(invalid)):
                    path.write_bytes(preamble + (required if invalid else unused) + invalid)
                    with self.assertRaises(ValueError):
                        mirae_bpch.read_selected(path, 2015, 1)


if __name__ == "__main__":
    unittest.main()

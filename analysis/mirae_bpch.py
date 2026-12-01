"""Read the chemistry and grid-alignment diagnostics and retain the monthly cache's grid and time checks."""
import calendar
import datetime
import hashlib
import struct

import numpy as np


# Native category, tracer number, unit and number of vertical levels in these runs.
DIAGNOSTICS = {
    ("BC-ANTH", 34): ("kg", 1), ("SO2-AN-$", 26): ("kg S", 2),
    ("PEDGE-$", 1): ("mb", 1), ("DAO-FLDS", 5): ("K", 1), ("DAO-FLDS", 19): ("K", 1),
    ("BXHGHT-$", 2): ("", 47), ("DXYP", 1): ("m2", 1),
    **{("IJ-AVG-$", n): ("", 47) for n in (26, 27, 34, 36)},
    **{("OD-MAP-$", n): ("unitless", 38) for n in (4, 6, 9, 12, 15, 18)},
}


def source_entry(info, path):
    s = path.stat()
    digest = "selected_records_sha256" if "selected_records_sha256" in info else "sha256"
    return {"path": str(path.resolve()), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns, digest: info[digest]}


def read_selected(path, year, month):
    """Validate every header, skip unused payloads and hash the selected headers and arrays."""
    before = path.stat()
    start = (datetime.date(year, month, 1) - datetime.date(1985, 1, 1)).days * 24
    end = start + calendar.monthrange(year, month)[1] * 24
    fields, seen, digest = {}, set(), hashlib.sha256()
    with path.open("rb") as f:
        def header(size, allow_eof=False):
            marker = f.read(4)
            if allow_eof and not marker:
                return None
            if marker != struct.pack(">i", size):
                raise ValueError(f"Invalid {size}-byte BPCH record in {path} at {f.tell()}")
            data = f.read(size)
            if len(data) != size or f.read(4) != marker:
                raise ValueError(f"Truncated BPCH record in {path} at {f.tell()}")
            return data

        if not header(40).startswith(b"CTM bin 02"):
            raise ValueError(f"Unsupported BPCH file: {path}")
        header(80)
        while (grid := header(36, allow_eof=True)) is not None:
            model, dx, dy, half, center = struct.unpack(">20s2f2i", grid)
            if not (model.strip().startswith(b"GRIMS") and dx == 1.875 and
                    abs(dy - 180/94) < 1e-6 and (half, center) == (0, 1)):
                raise ValueError(f"Invalid T62 BPCH grid in {path}")
            desc = header(168)
            key = desc[:40].decode().strip(), struct.unpack_from(">i", desc, 40)[0]
            times = struct.unpack_from(">2d", desc, 84)
            ni, nj, nl, ii, jj, ll, skip = struct.unpack_from(">7i", desc, 140)
            size = ni * nj * nl * 4
            if (key in seen or times != (start, end) or (ni, nj, ii, jj, ll) != (192, 94, 1, 1, 1)
                    or not 1 <= nl <= 100 or skip != size + 8):
                raise ValueError(f"Duplicate or invalid BPCH metadata in {path}: {key}")
            seen.add(key)
            marker = f.read(4)
            if marker != struct.pack(">i", size):
                raise ValueError(f"Wrong BPCH data length in {path}: {key}")
            if key in DIAGNOSTICS:
                if (desc[44:84].decode().strip(), nl) != DIAGNOSTICS[key]:
                    raise ValueError(f"Unexpected BPCH units or levels in {path}: {key}")
                raw = f.read(size)
                if len(raw) != size:
                    raise ValueError(f"Truncated BPCH data in {path}: {key}")
                digest.update(grid)
                digest.update(desc)
                digest.update(raw)
                fields[key] = np.frombuffer(raw, ">f4").reshape(nl, nj, ni).astype(float)
            else:
                f.seek(size, 1)
            if f.read(4) != marker:
                raise ValueError(f"Invalid BPCH end marker in {path}: {key}")
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Input changed during BPCH read: {path}")
    if fields.keys() != DIAGNOSTICS.keys():
        raise ValueError(f"Missing required BPCH diagnostics in {path}: {DIAGNOSTICS.keys() - fields.keys()}")
    return fields, {"selected_records_sha256": digest.hexdigest()}

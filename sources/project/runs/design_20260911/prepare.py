#!/usr/bin/env python3
"""Build a new, isolated input snapshot; never submit or execute GRIMs.

Binary format and mask reproduce MAKE_EA_AAER/make_ea_aaer.py (2026-05-15
registration fix). Unlike that older generator, only anthropogenic BC/SO2 change.
"""
import hashlib
import json
import os
import re
import shutil
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
EMISSIONS = Path("/home/ginseng15/MESM/EMISSIONS")
INITIAL = Path("/home/ginseng15/initial_condition")
SHAPE = (12, 94, 192)
TERRAIN = ('slmsk', 'oroggd', 'mtnvar', 'orogrd', 'orospc',
           'orogrd.smth', 'orospc.smth')


def stage_terrain(source, target=None):
    """Check the complete mtn output set before copying; never overwrite."""
    for name in TERRAIN:
        path = Path(source) / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Missing/empty prepared terrain: ' + str(path))
        if target is not None and (Path(target) / name).exists():
            raise FileExistsError(str(Path(target) / name))
    if target is not None:
        for name in TERRAIN:
            with (Path(source) / name).open('rb') as src, (Path(target) / name).open('xb') as dst:
                shutil.copyfileobj(src, dst)


def read_bin(path):
    raw = Path(path).read_bytes()
    size = int(np.prod(SHAPE)) * 4
    marker = struct.pack(">I", size)
    if len(raw) != size + 8 or raw[:4] != marker or raw[-4:] != marker:
        raise ValueError("invalid Fortran big-endian single record: " + str(path))
    return np.frombuffer(raw[4:-4], dtype=">f4").reshape(SHAPE).astype(np.float32)


def write_bin(path, data):
    if data.shape != SHAPE or not np.all(np.isfinite(data)):
        raise ValueError("invalid emission array")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.astype(">f4").tobytes()
    marker = struct.pack(">I", len(payload))
    with path.open("xb") as stream:
        stream.write(marker + payload + marker)


def scale_case(baseline, destination, mask, factors):
    destination.mkdir()  # Refuse overwrite, including a partially prepared case.
    for source in sorted(baseline.rglob("*.bin")):
        target = destination / source.relative_to(baseline)
        factor = factors.get(source.parent.name, 1.0)
        if "_anthro_" in source.name and factor != 1.0:
            data = read_bin(source)
            data[:, mask] *= np.float32(factor)
            write_bin(target, data)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(source), str(target))  # Portable, no external symlinks.


def co2_source(source):
    changed, count = re.subn(r"(data ssp126_co2 /\s*&\s*)399\.949,",
                             r"\g<1>419.350,", source)
    if count != 1:
        raise ValueError("expected exactly one baseline SSP126 CO2 entry")
    return changed


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relocate_makefiles(tree, payload):
    """Bulk path-only relocation; cannot install over the original srcs/bin."""
    for path in tree.rglob("Makefile*"):
        if path.is_file():
            text = path.read_text()
            text = text.replace(str(PROJECT / "srcs"), str(tree))
            text = text.replace(str(PROJECT / "libs/lib"), str(payload / "build_lib"))
            path.write_text(text)


def main():
    dest = HERE / "payload"
    dest.mkdir()  # One-time generation only; never replace an existing payload.
    protected = [PROJECT / "runs/production.job", PROJECT / "runs/input.geos",
                 PROJECT / "srcs/bin/fcst.x",
                 PROJECT / "srcs/src/fcst/module_ra_rrtmg_lw.F90"]
    raw_root = EMISSIONS / "EA_AAER/x1"
    protected += sorted(raw_root.glob("*/*2015.bin"))
    provenance = {str(p): sha256(p) for p in protected}
    grid = json.loads((EMISSIONS / "MAKE_EA_AAER/grid_info.json").read_text())
    lat = np.asarray(grid["lats"])[::-1]
    lon = -180 + np.arange(192) * 1.875
    mask = ((lat[:, None] >= 18.1) & (lat[:, None] <= 54.9)
            & (lon[None, :] >= 93.1) & (lon[None, :] <= 134.9))
    if int(mask.sum()) != 418:
        raise ValueError("mask must contain 418 cells")
    (dest / "grid_info.json").write_text(json.dumps(grid, indent=2) + "\n")
    np.save(str(dest / "ea_mask.npy"), mask)
    emis = dest / "emissions"
    emis.mkdir()
    scale_case(raw_root, emis / "CTL", mask, {})
    for name, factors in (("BCSO2", {"BC": .7, "SO2": .4}),
                          ("BC", {"BC": .7}), ("SO2", {"SO2": .4})):
        scale_case(emis / "CTL", emis / name, mask, factors)

    shutil.copytree(str(PROJECT / "srcs/bin"), str(dest / "bin_ctl"))
    shutil.copytree(str(PROJECT / "srcs"), str(dest / "srcs_ctl"),
                    ignore=shutil.ignore_patterns(".git"))
    shutil.copytree(str(PROJECT / "libs/lib"), str(dest / "build_lib"))
    shutil.copytree(str(PROJECT / "srcs"), str(dest / "srcs_co2"),
                    ignore=shutil.ignore_patterns(".git"))
    co2 = dest / "srcs_co2/src/fcst/module_ra_rrtmg_lw.F90"
    co2.write_text(co2_source(co2.read_text()))
    # Never install into the original srcs tree, even if make is invoked directly.
    makefile = dest / "srcs_co2/src/fcst/Makefile"
    text = makefile.read_text().replace(str(PROJECT / "srcs/bin"), "../../bin")
    makefile.write_text(text)
    relocate_makefiles(dest / "srcs_ctl", dest)
    relocate_makefiles(dest / "srcs_co2", dest)

    inputs = dest / "initial"
    inputs.mkdir()
    sources = {
        "sst_ctl.2015ns.monthly3d.nc": INITIAL / "MESM_DSST/mesm.ctrl.2015ns.monthly3d.nc",
        "sst_ramip.2015ns.monthly3d.nc": INITIAL / "MESM_DSST/mesm.x05nc05sst.2015ns.monthly3d.nc",
        "sig.anl.2015010100.ieee": INITIAL / "R2/2015/sig.anl.2015010100.ieee",
        "sfc.anl.2015010100.ieee": INITIAL / "R2/2015/sfc.anl.2015010100.ieee",
    }
    sources.update({name: PROJECT / "runs/fSST_CTRLNS" / name
                    for name in TERRAIN})
    for name, source in sources.items():
        shutil.copy2(str(source), str(inputs / name))
        provenance[str(source)] = sha256(source)
    shutil.copytree(str(PROJECT / "runs/pramtbl"), str(dest / "pramtbl"))
    shutil.copytree(str(PROJECT / "libs/etc"), str(dest / "etc"))
    shutil.copy2(str(PROJECT / "runs/input.geos"), str(dest / "input.geos.template"))

    helpers = dest / "runscr"
    helpers.mkdir()
    for name in ("namelist", "chgr", "sfc0", "fcstparm"):
        source = PROJECT / "runs/runscr" / name
        text = source.read_text()
        text = text.replace(str(PROJECT / "runs/../srcs/bin"), "${BASE_BIN}")
        text = text.replace(str(PROJECT / "libs/con"), "${LIB_CON}")
        text = text.replace("rm -rf $PROG.x", 'rm -f "$PROG.x"')
        (helpers / name).write_text(text)
        (helpers / name).chmod(0o755)
        provenance[str(source)] = sha256(source)
    # Snapshot the repaired, reviewed CTL-derived driver. Do not regenerate an
    # incomplete subset of the legacy script and silently lose validation guards.
    shutil.copy2(str(HERE / 'annual-driver.sh'), str(dest / 'annual-driver.sh'))
    provenance[str(PROJECT / "libs/etc/maketim")] = sha256(PROJECT / "libs/etc/maketim")
    (dest / "original-sha256.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("Prepared new inputs and source snapshot:", dest)
    print("No compile, submission, preprocessing or model integration performed.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) in (3, 4) and sys.argv[1] == '--terrain':
        stage_terrain(sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None)
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit('Usage: prepare.py [--terrain SOURCE [DESTINATION]]')

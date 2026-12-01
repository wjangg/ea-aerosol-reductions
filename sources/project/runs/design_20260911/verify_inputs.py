#!/usr/bin/env python3
"""Read-only scientific/build verification. --seal writes local release evidence only."""
import argparse
import calendar
import json
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

import prepare

ROOT = Path(__file__).resolve().parent
PAYLOAD = ROOT / "payload"


def executable_ghgs(binary):
    """Read SSP126 tables from the ELF .data section, without executing the binary."""
    sections = subprocess.check_output(["objdump", "-h", str(binary)], universal_newlines=True)
    section = next(line.split() for line in sections.splitlines() if " .data " in line)
    address, offset = int(section[3], 16), int(section[5], 16)
    symbols = subprocess.check_output(["nm", "-a", str(binary)], universal_newlines=True)
    data = binary.read_bytes()
    tables = {}
    for line in symbols.splitlines():
        match = re.search(r"\$SSP126_([A-Z0-9]+)\.", line)
        if match:
            pos = int(line.split()[0], 16) - address + offset
            tables[match[1]] = struct.unpack_from("<86d", data, pos)
    if set(tables) != {"CO2", "CH4", "N2O", "CFC11", "CFC12", "HCFC22", "CCL4"}:
        raise ValueError("SSP126 compiled symbols missing")
    return tables


def verify(originals=False):
    assert (ROOT / 'annual-driver.sh').read_bytes() == (PAYLOAD / 'annual-driver.sh').read_bytes()
    baseline = PAYLOAD / "emissions/CTL"
    files = sorted(baseline.glob("*/*.bin"))
    assert len(files) == 27
    mask = np.load(str(PAYLOAD / "ea_mask.npy"))
    assert mask.shape == (94, 192) and int(mask.sum()) == 418
    grid = json.loads((PAYLOAD / "grid_info.json").read_text())
    nodes, weights = np.polynomial.legendre.leggauss(94)
    lat = np.rad2deg(np.arcsin(nodes))
    np.testing.assert_allclose(lat, np.asarray(grid["lats"])[::-1], atol=2e-6, rtol=0)
    lon = -180 + np.arange(192) * 1.875
    independent_mask = ((lat[:, None] >= 18.1) & (lat[:, None] <= 54.9)
                        & (lon[None, :] >= 93.1) & (lon[None, :] <= 134.9))
    np.testing.assert_array_equal(mask, independent_mask)
    area = 6371000.0**2 * weights[:, None] * (2 * np.pi / 192) * np.ones((1, 192))
    seconds = np.array([calendar.monthrange(2015, m)[1] * 86400 for m in range(1, 13)])
    def total(data):
        return float(np.sum(data.astype(float) * mask * area * seconds[:, None, None]) / 1e9)
    emissions = []
    for case, factors in (("BCSO2", {"BC": .7, "SO2": .4}),
                          ("SO2", {"SO2": .4}), ("BC", {"BC": .7})):
        assert len(list((PAYLOAD / "emissions" / case).glob("*/*.bin"))) == 27
        for src in files:
            dst = PAYLOAD / "emissions" / case / src.relative_to(baseline)
            original = prepare.read_bin(src)
            changed = prepare.read_bin(dst)
            factor = factors.get(src.parent.name, 1) if "_anthro_" in src.name else 1
            expected = original.copy()
            expected[:, mask] *= np.float32(factor)
            np.testing.assert_array_equal(changed, expected)
            assert np.all(changed >= 0) and np.all(np.isfinite(changed))
            if factor == 1:
                assert src.read_bytes() == dst.read_bytes()
            else:
                emissions.append(dict(case=case, species=src.parent.name,
                                      ctl_Tg_yr=total(original), case_Tg_yr=total(changed),
                                      reduction_Tg_yr=total(original)-total(changed)))
    ctl = executable_ghgs(PAYLOAD / "bin_ctl/fcst.x")
    co2 = executable_ghgs(PAYLOAD / "srcs_co2/bin/fcst.x")
    assert abs(ctl["CO2"][0] - 399.949) < 1e-9
    assert abs(co2["CO2"][0] - 419.350) < 1e-9
    assert co2["CO2"][1:] == ctl["CO2"][1:]
    for species in set(ctl) - {"CO2"}:
        assert co2[species] == ctl[species]
    source_ctl = (PAYLOAD / "srcs_ctl/src/fcst/module_ra_rrtmg_lw.F90").read_text()
    source_co2 = (PAYLOAD / "srcs_co2/src/fcst/module_ra_rrtmg_lw.F90").read_text()
    assert prepare.co2_source(source_ctl) == source_co2
    assert re.search(r"^\s*idx = 1\s*$", source_co2, re.M)
    with Dataset(PAYLOAD / "initial/sst_ctl.2015ns.monthly3d.nc") as nc:
        sst_lat = nc.variables["lat"][:]
        assert len(sst_lat) == 94 and np.all(np.diff(sst_lat) < 0)
        assert len(nc.dimensions["time"]) == 12
    with Dataset(PAYLOAD / "initial/sst_ramip.2015ns.monthly3d.nc") as nc:
        np.testing.assert_array_equal(nc.variables["lat"][:], sst_lat)
        assert len(nc.dimensions["time"]) == 12
    if originals:
        source_hashes = json.loads((PAYLOAD / "original-sha256.json").read_text())
        for path, digest in source_hashes.items():
            assert prepare.sha256(path) == digest, "Original changed: " + path
        assert prepare.sha256(PAYLOAD / "bin_ctl/fcst.x") == source_hashes[str(prepare.PROJECT / "srcs/bin/fcst.x")]
        for name in prepare.TERRAIN:
            assert prepare.sha256(PAYLOAD / "initial" / name) == prepare.sha256(prepare.PROJECT / "runs/fSST_CTRLNS" / name)
    # Only the date arithmetic utility runs here; no GRIMs/preprocessor execution.
    hours = int(subprocess.check_output([str(PAYLOAD / "etc/maketim"),
                                        "2015010100", "-d", "2035010100"]))
    assert hours == 175320
    return dict(status="PASS: input, compiled-GHG and calendar checks; NO MODEL RUN",
                mask_cells=418, years="2015-2034", hours=hours,
                co2_ctl_ppm=ctl["CO2"][0], co2_experiment_ppm=co2["CO2"][0],
                other_ssp126_GHG_tables_identical=True, emissions=emissions,
                original_hashes_checked=originals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--originals", action="store_true", help="Check climate2 original sources too")
    parser.add_argument("--seal", action="store_true", help="Write verification JSON and payload SHA256 manifest")
    args = parser.parse_args()
    result = verify(args.originals)
    print(json.dumps(result, indent=2))
    if args.seal:
        (ROOT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
        paths = sorted(p for p in PAYLOAD.rglob("*") if p.is_file())
        (ROOT / "PAYLOAD.sha256").write_text("".join(
            prepare.sha256(p) + "  " + str(p.relative_to(ROOT)) + "\n" for p in paths))

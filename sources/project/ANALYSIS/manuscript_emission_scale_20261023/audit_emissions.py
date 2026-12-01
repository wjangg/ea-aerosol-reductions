"""Integrate the current prescribed emissions without modifying any input."""
import calendar
import csv
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DESIGN = ROOT / "runs/design_20260911"
PAYLOAD = DESIGN / "payload"
SHAPE = (12, 94, 192)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    raw = path.read_bytes()
    size = int(np.prod(SHAPE)) * 4
    marker = struct.pack(">I", size)
    assert len(raw) == size + 8 and raw[:4] == raw[-4:] == marker, path
    result = np.frombuffer(raw[4:-4], dtype=">f4").reshape(SHAPE)
    assert np.isfinite(result).all() and (result >= 0).all(), path
    return result


def main():
    files = sorted((PAYLOAD / "emissions").glob("*/*/*.bin"))
    protected = {str(p): sha(p) for p in files}
    mask = np.load(PAYLOAD / "ea_mask.npy")
    nodes, weights = np.polynomial.legendre.leggauss(94)
    lat = np.rad2deg(np.arcsin(nodes))
    lon = -180 + np.arange(192) * 1.875
    independent = ((lat[:, None] >= 18.1) & (lat[:, None] <= 54.9)
                   & (lon[None, :] >= 93.1) & (lon[None, :] <= 134.9))
    np.testing.assert_array_equal(mask, independent)
    assert mask.sum() == 418
    area = 6371000.0 ** 2 * weights[:, None] * (2 * np.pi / 192) * np.ones((1, 192))
    np.testing.assert_allclose(area.sum(), 4 * np.pi * 6371000.0 ** 2)
    seconds = np.array([calendar.monthrange(2015, m)[1] * 86400 for m in range(1, 13)])
    factor_checks = []
    baseline = PAYLOAD / "emissions/CTL"
    for case, factors in (("BCSO2", {"BC": .7, "SO2": .4}),
                          ("BC", {"BC": .7}), ("SO2", {"SO2": .4})):
        sources = sorted(baseline.glob("*/*.bin"))
        assert len(sources) == len(list((PAYLOAD / "emissions" / case).glob("*/*.bin"))) == 27
        for src in sources:
            dst = PAYLOAD / "emissions" / case / src.relative_to(baseline)
            expected = read(src).astype(np.float32)
            factor = factors.get(src.parent.name, 1.) if "_anthro_" in src.name else 1.
            expected[:, mask] *= np.float32(factor)
            np.testing.assert_array_equal(read(dst), expected)
            if factor == 1:
                assert protected[str(src)] == protected[str(dst)]
        factor_checks.append(case)

    rows = []
    for species in ("BC", "SO2"):
        filename = f"{species}/SSP126_anthro_{species}_2015.bin"
        ctl = read(baseline / filename).astype(float)
        reduced = read(PAYLOAD / "emissions/BCSO2" / filename).astype(float)
        openburn = read(baseline / f"{species}/SSP126_openburn_{species}_2015.bin").astype(float)
        for season, months in (("annual", np.arange(12)), ("JJA", np.array([5, 6, 7]))):
            def total(data, region=1):
                return float((data[months] * area * region * seconds[months, None, None]).sum() / 1e9)
            global_ctl, region_ctl = total(ctl), total(ctl, mask)
            reduction = total(ctl - reduced)
            np.testing.assert_allclose(reduction, total(ctl - reduced, mask), rtol=1e-14)
            rows.append(dict(species=species, period=season,
                mass_basis="C" if species == "BC" else "SO2",
                unit="Tg/year" if season == "annual" else "Tg/JJA",
                ctl_global_anthro=global_ctl, ctl_mask_anthro=region_ctl,
                case_global_anthro=total(reduced), case_mask_anthro=total(reduced, mask),
                reduction=reduction, mask_reduction_percent=100 * reduction / region_ctl,
                global_anthro_reduction_percent=100 * reduction / global_ctl,
                ctl_global_openburn=total(openburn),
                global_anthro_plus_openburn_reduction_percent=100 * reduction / total(ctl + openburn)))
    assert protected == {str(p): sha(p) for p in files}
    with (HERE / "emission_scale.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status="PASS", calendar="2015, 365 days; rates repeated in the simulations",
                  formula="sum(monthly kg species m-2 s-1 * Gaussian cell area * calendar month seconds) / 1e9",
                  mask_cells=int(mask.sum()), cases_checked=factor_checks,
                  unperturbed_files_byte_identical=True, outside_mask_unchanged=True,
                  all_input_files_unchanged=True, input_sha256=protected,
                  ancillary_sha256={str(p): sha(p) for p in (PAYLOAD / "ea_mask.npy", DESIGN / "run.sh")},
                  rows=rows)
    (HERE / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "rows": rows}, indent=2))


if __name__ == "__main__":
    main()

"""Extract the Table S3 cloud series from the 360 prescribed-SST monthly outputs."""
import argparse
import csv
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "locations", type=Path, help="CSV with experiment,run_id,year,month,filename"
    )
    parser.add_argument(
        "runs", type=Path, help="Parent of the relative filenames in the locations CSV"
    )
    parser.add_argument("grid", type=Path, help="2015 CTL cache with lat, lon and land")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.grid) as grid:
        lat, lon, land = (grid[key] for key in ("lat", "lon", "land"))
    mask = (
        land
        & ((lat >= 20) & (lat <= 53))[:, None]
        & ((lon >= 95) & (lon <= 133))[None, :]
    )
    assert mask.sum() == 274
    weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], mask.shape)[mask]
    rows = []
    with args.locations.open() as src:
        records = list(csv.DictReader(src))
    cases = {"CTRLNS", "BC", "SO2", "CO2", "BCSO2", "BCSO2_SST"}
    expected = {(c, y, m) for c in cases for y in range(2015, 2035) for m in (6, 7, 8)}
    actual = {(r["experiment"], int(r["year"]), int(r["month"])) for r in records}
    assert len(records) == len(expected) and actual == expected
    for r in records:
        with Dataset(args.runs / r["filename"]) as ds:
            np.testing.assert_allclose(ds["lat"][:], lat, atol=0.0001)
            np.testing.assert_allclose(ds["lon"][:], lon, atol=0.0001)
            for key in ("tcld", "lcld"):
                values = ds[key][0][mask]
                assert ds[key].units == "%" and not np.ma.getmaskarray(values).any()
                assert (
                    np.isfinite(values).all()
                    and 0 <= values.min() <= values.max() <= 100.01
                )
                rows.append(
                    (
                        r["experiment"],
                        r["year"],
                        r["month"],
                        key,
                        np.average(np.asarray(values, dtype=float), weights=weights),
                    )
                )
    with args.output.open("w") as dst:
        writer = csv.writer(dst)
        writer.writerow(("experiment", "year", "month", "metric", "value"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()

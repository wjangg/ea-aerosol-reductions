"""Extract only annual JJA fields actually used by the MIRAE-ESM map renderers."""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grims", type=Path, help="Cache with experiment/year.npz")
    parser.add_argument(
        "chemistry_index",
        type=Path,
        help="CSV with experiment,year,filename relative to chemistry root",
    )
    parser.add_argument("chemistry", type=Path)
    parser.add_argument(
        "absorption", type=Path, help="Validated absorption_radiation_jja.npz"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import csv

    with args.chemistry_index.open() as src:
        chemistry = {
            (r["experiment"], int(r["year"])): args.chemistry / r["filename"]
            for r in csv.DictReader(src)
        }
    years = range(2015, 2035)
    cases = ("CTRLNS", "CO2", "BCSO2", "BC", "SO2", "BCSO2_SST")
    data = {}
    with np.load(args.absorption) as radiation:
        np.testing.assert_array_equal(radiation["years"], list(years))
        for case in cases:
            annual = {}
            for year in years:
                with np.load(args.grims / case / f"{year}.npz") as nc:
                    for key in ("lat", "lon", "land"):
                        if key not in data:
                            data[key] = nc[key]
                        np.testing.assert_array_equal(nc[key], data[key])
                    jja = np.isin(nc["months"], [6, 7, 8])
                    np.testing.assert_array_equal(nc["months"][jja], [6, 7, 8])
                    fields = {k: nc[k][jja].astype(float) for k in ("tas", "huss")}
                    fields["huss"] *= 1000
                    if case in ("CTRLNS", "CO2", "BCSO2"):
                        for net, down, up in (
                            ("swnet", "rsds", "rsus"),
                            ("lwnet", "rlds", "rlus"),
                        ):
                            fields[net] = nc[down][jja].astype(float) - nc[up][
                                jja
                            ].astype(float)
                        for k in ("hfss", "hfls"):
                            fields[k] = nc[k][jja].astype(float)
                    for k, v in fields.items():
                        annual.setdefault(k, []).append(v.mean(axis=0))
                if case in ("CTRLNS", "BC", "SO2", "BCSO2"):
                    with np.load(chemistry[case, year]) as chem:
                        np.testing.assert_allclose(chem["lat"], data["lat"], atol=2e-6)
                        np.testing.assert_array_equal(chem["lon"], data["lon"])
                        jja = np.isin(chem["months"], [6, 7, 8])
                        np.testing.assert_array_equal(chem["months"][jja], [6, 7, 8])
                        for k in ("aod550_bc", "aod550_so4"):
                            annual.setdefault(k, []).append(
                                chem[k][jja]
                                .astype(float)
                                .mean(axis=0)
                                .astype(np.float32)
                            )
            for key, series in annual.items():
                data[f"{case}_{key}"] = np.stack(series)
            if case in ("CTRLNS", "BC", "SO2", "BCSO2"):
                for key in ("irf_toa", "irf_sfc"):
                    data[f"{case}_{key}"] = radiation[f"{case}_{key}"]
    np.savez_compressed(args.output, **data)


if __name__ == "__main__":
    main()

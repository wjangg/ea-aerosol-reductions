"""Recompute the published MODIS JJA series on its native grid, 2003-2023."""
import argparse
import csv
from datetime import date
from pathlib import Path
import sys
import warnings
import numpy as np
import xarray as xr


COMPOUND = Path(__file__).resolve().parents[1] / "sources/task2/script-01/compound"
PRODUCTS = ("MOD08_M3", "MYD08_M3")
sys.path.insert(0, str(COMPOUND / "prepro"))


def read_jja(data_dir, year, from_hdf):
    if not from_hdf:
        with xr.open_dataset(data_dir / f"modis_aod550_{year}.nc") as ds:
            return ds["aod550"].where(ds.time.dt.month.isin([6, 7, 8]), drop=True).load()

    from process_modis_aod_to_nc import LAT, LON, load_aod

    fields, times = [], []
    for month in (6, 7, 8):
        doy = date(year, month, 1).strftime("%j")
        platforms = []
        for product in PRODUCTS:
            folder = data_dir / product / str(year) / doy
            pattern = f"{product}.A{year}{doy}.061.*.hdf"
            files = sorted(folder.glob(pattern))
            if len(files) != 1:
                raise ValueError(f"Expected one granule for {year}-{month:02}: {folder / pattern}, found {len(files)}")
            platforms.append(load_aod(str(files[0])))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
            fields.append(np.nanmean(np.stack(platforms), axis=0))
        times.append(np.datetime64(date(year, month, 15)))
    return xr.DataArray(np.stack(fields), name="aod550", dims=("time", "lat", "lon"),
                        coords={"time": times, "lat": LAT, "lon": LON})


def annual_means(data_dir, mask_file, map_out=None):
    from_hdf = any((data_dir / p).is_dir() for p in PRODUCTS)
    if from_hdf and not all((data_dir / p).is_dir() for p in PRODUCTS):
        raise FileNotFoundError(f"The MODIS L3 root needs both {' and '.join(PRODUCTS)}")
    with xr.open_dataset(mask_file) as ds:
        lsm = ds["lsm"].squeeze().rename({"latitude": "lat", "longitude": "lon"})
        lsm = lsm.sel(lat=slice(54, 19), lon=slice(94, 134)).load().sortby("lat")

    rows = []
    seasonal_means = {}
    map_fields = []
    for year in range(2003, 2024):
        full = read_jja(data_dir, year, from_hdf)
        da = full.sel(lat=slice(20, 53), lon=slice(95, 133))
        np.testing.assert_array_equal(da.time.dt.month.values, [6, 7, 8])
        np.testing.assert_array_equal(da.time.dt.year.values, [year]*3)
        if map_out and year >= 2005:
            area = full.sel(lat=slice(10, 63), lon=slice(60, 168))
            if map_fields:
                np.testing.assert_array_equal(area.lat.values, lat)
                np.testing.assert_array_equal(area.lon.values, lon)
            lat, lon = area.lat.values, area.lon.values
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
                map_fields.append(np.nanmean(area.values, axis=0))
        land = (
            lsm.sel(lat=da.lat.values, lon=da.lon.values, method="nearest").values > 0.5
        )
        mask = xr.DataArray(
            land, coords={"lat": da.lat, "lon": da.lon}, dims=("lat", "lon")
        )
        field = da.where(mask)
        monthly = field.weighted(np.cos(np.deg2rad(da.lat))).mean(
            ["lat", "lon"], skipna=True
        )
        assert np.isfinite(monthly.values).all(), year
        value = float(monthly.mean("time", skipna=True))
        # Independently verify the existing monthly-first weighting convention.
        arr = da.transpose("time", "lat", "lon").values
        valid = np.isfinite(arr) & land[None, :, :]
        weights = np.cos(np.deg2rad(da.lat.values.astype(float)))[None, :, None] * land
        check = (
            np.sum(np.where(valid, arr, 0) * weights, axis=(1, 2))
            / np.sum(valid * weights, axis=(1, 2))
        ).mean()
        np.testing.assert_allclose(value, check, atol=5e-7, rtol=0)
        # Fig. 2b first forms one seasonal value per cell. Missing pixel-months
        # make this operation distinct from the Fig. 1c monthly-first average.
        seasonal = da.mean("time", skipna=True).values
        good = land & np.isfinite(seasonal)
        seasonal_means[year] = np.average(
            seasonal[good], weights=np.broadcast_to(weights[0], land.shape)[good]
        )
        rows.append(dict(dataset="MODIS", mask="land", year=year, aod=value))
        print(f"MODIS {year}: {value:.8f}", flush=True)

    if map_out:
        sys.path.insert(0, str(COMPOUND / "analysis"))
        import step_A3_modis_jja_aod_diff_map as aod

        fields, years = np.stack(map_fields), np.arange(2005, 2024)
        early, _ = aod.period_mean(fields, years, aod.P1_RANGE)
        late, _ = aod.period_mean(fields, years, aod.P2_RANGE)
        map_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(map_out, aod_diff=late - early, alat=lat, alon=lon)
    return rows, seasonal_means


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", type=Path, help="Root containing MOD08_M3 and MYD08_M3, or directory of combined annual NetCDF files"
    )
    p.add_argument("mask", type=Path, help="ERA5 land fraction NetCDF")
    p.add_argument("output", type=Path, help="Destination CSV")
    p.add_argument(
        "--comparison-out", type=Path, help="Fig. 2b land anomalies relative to 2010"
    )
    p.add_argument("--map-out", type=Path, help="Fig. S3 AOD difference field and its coordinates (NPZ).")
    args = p.parse_args()
    rows, seasonal_means = annual_means(args.data, args.mask, args.map_out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=["dataset", "mask", "year", "aod"])
        writer.writeheader()
        writer.writerows(rows)
    if args.comparison_out:
        args.comparison_out.parent.mkdir(parents=True, exist_ok=True)
        with args.comparison_out.open("w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["dataset", "mask", "year", "value"])
            for y in range(2010, 2024):
                writer.writerow(
                    ["MODIS", "land", y, seasonal_means[y] - seasonal_means[2010]]
                )


if __name__ == "__main__":
    main()

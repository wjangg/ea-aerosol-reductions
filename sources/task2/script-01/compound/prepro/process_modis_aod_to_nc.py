"""Build per-year monthly netCDF of MODIS Combined Dark Target + Deep Blue AOD@550nm.

Sources:
  Terra: /geodata1/MODIS/MOD08_M3/{YYYY}/{DDD}/MOD08_M3.A*.hdf
  Aqua : /geodata1/MODIS/MYD08_M3/{YYYY}/{DDD}/MYD08_M3.A*.hdf

SDS used (verified by /tmp/inspect_modis_target.py, 2026-05-05):
  AOD_550_Dark_Target_Deep_Blue_Combined_Mean_Mean
    long_name : "...: Mean of Daily Mean"
    int16, scale_factor=0.001, add_offset=0, _FillValue=-9999, valid_range=[0,5000]
    shape=(180,360), XDim=lon (-179.5..179.5 ascending),
                     YDim=lat (89.5 -> -89.5 DESCENDING in raw HDF)
    -> we flip axis 0 so output nc has lat ascending (-89.5..89.5).

Combined output:
  aod550 = nanmean(Terra, Aqua) per (month, lat, lon)
  - both valid  -> arithmetic mean
  - one  valid  -> that value
  - both NaN    -> NaN

One nc per year, dims=(time=12, lat=180, lon=360). Months without data → NaN slab.

Output: /geodata1/MODIS/monthly_aod550_combined/modis_aod550_{YYYY}.nc
"""
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyhdf.SD import SD, SDC

SDS_NAME = "AOD_550_Dark_Target_Deep_Blue_Combined_Mean_Mean"
SCALE = 0.001
FILL = -9999
VALID_RAW_MIN, VALID_RAW_MAX = 0, 5000

LAT = np.arange(-89.5, 90.0, 1.0, dtype=np.float32)  # 180
LON = np.arange(-179.5, 180.0, 1.0, dtype=np.float32)  # 360

TERRA_ROOT = Path("/geodata1/MODIS/MOD08_M3")
AQUA_ROOT = Path("/geodata1/MODIS/MYD08_M3")
OUT_DIR = Path("/geodata1/MODIS/monthly_aod550_combined")


def load_aod(path: str) -> np.ndarray:
    """Load AOD SDS from HDF4, return (180,360) float32 with NaN for invalid.
    Output lat axis is ascending (-89.5..89.5) — raw is N->S, so we flip."""
    hdf = SD(path, SDC.READ)
    sds = hdf.select(SDS_NAME)
    raw = sds.get().astype(np.int32)
    sds.endaccess()
    hdf.end()
    valid = (raw != FILL) & (raw >= VALID_RAW_MIN) & (raw <= VALID_RAW_MAX)
    out = np.where(valid, raw.astype(np.float32) * SCALE, np.nan).astype(np.float32)
    return out[::-1, :]  # flip lat axis: HDF YDim is N->S, output is S->N


def doy_to_month(yr: int, doy: int) -> int:
    return (datetime(yr, 1, 1) + timedelta(days=doy - 1)).month


def populate_year(yr: int, root: Path) -> np.ndarray:
    """Build (12,180,360) array for one satellite for one year."""
    arr = np.full((12, 180, 360), np.nan, dtype=np.float32)
    sat_dir = root / str(yr)
    if not sat_dir.exists():
        return arr
    for hdf_path in sorted(sat_dir.glob("*/*.hdf")):
        try:
            doy = int(hdf_path.stem.split(".")[1][5:])
        except (IndexError, ValueError):
            print(f"    WARN: cannot parse DOY from {hdf_path.name}", file=sys.stderr)
            continue
        m = doy_to_month(yr, doy)
        arr[m - 1] = load_aod(str(hdf_path))
    return arr


def make_year_nc(yr: int) -> Path:
    terra = populate_year(yr, TERRA_ROOT)
    aqua = populate_year(yr, AQUA_ROOT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        combined = np.nanmean(np.stack([terra, aqua]), axis=0).astype(np.float32)

    times = pd.date_range(f"{yr}-01-01", periods=12, freq="MS") + pd.Timedelta(days=14)

    da = xr.DataArray(
        combined,
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": LAT, "lon": LON},
        name="aod550",
        attrs={
            "long_name": "Combined Dark Target & Deep Blue AOD at 0.55 micron, Terra+Aqua mean of daily mean",
            "units": "1",
            "source_sds": SDS_NAME,
            "source": "MOD08_M3 + MYD08_M3 v6.1 (LAADS DAAC)",
            "combine_method": "per-pixel-month nanmean over Terra and Aqua",
            "valid_range_raw": "[0, 5000] (raw int16)",
            "scale_factor_applied": SCALE,
            "fill_value_raw": FILL,
        },
    )
    ds = da.to_dataset()
    ds["lat"].attrs = {"units": "degrees_north", "long_name": "latitude (cell center)"}
    ds["lon"].attrs = {"units": "degrees_east", "long_name": "longitude (cell center)"}
    ds["time"].attrs = {"long_name": "month center (15th)"}
    ds.attrs = {
        "title": f"MODIS Combined AOD550 Terra+Aqua monthly mean, {yr}",
        "history": f"Created {datetime.utcnow().isoformat()}Z by process_modis_aod_to_nc.py",
        "references": "Samset et al. 2025; MODIS L3 ATBD (MOD08_M3 v6.1)",
    }

    out_path = OUT_DIR / f"modis_aod550_{yr}.nc"
    enc = {
        "aod550": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32",
            "_FillValue": np.float32(np.nan),
        }
    }
    ds.to_netcdf(out_path, encoding=enc)

    valid_pct = 100.0 * np.sum(~np.isnan(combined)) / combined.size
    months_with_data = int(np.sum(~np.all(np.isnan(combined), axis=(1, 2))))

    ea_lat = (LAT >= 20) & (LAT <= 45)
    ea_lon = (LON >= 100) & (LON <= 130)
    ea = combined[:, ea_lat][:, :, ea_lon]
    ea_valid = ea[~np.isnan(ea)]
    ea_mean = float(ea_valid.mean()) if ea_valid.size else float("nan")

    print(
        f"  {yr}: {out_path.name}  months={months_with_data}/12  "
        f"valid={valid_pct:5.1f}%  EA-mean={ea_mean:.3f}"
    )
    return out_path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    years = sorted(
        {int(p.name) for p in TERRA_ROOT.glob("[0-9][0-9][0-9][0-9]") if p.is_dir()}
        | {int(p.name) for p in AQUA_ROOT.glob("[0-9][0-9][0-9][0-9]") if p.is_dir()}
    )
    years = [
        y
        for y in years
        if list((TERRA_ROOT / str(y)).glob("*/*.hdf"))
        or list((AQUA_ROOT / str(y)).glob("*/*.hdf"))
    ]
    print(f"Processing {len(years)} year(s): {years[0]}..{years[-1]}")
    print(f"Output dir: {OUT_DIR}")
    for yr in years:
        make_year_nc(yr)
    print(f"\nDone. {len(years)} files written under {OUT_DIR}")


if __name__ == "__main__":
    main()

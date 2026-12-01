"""Recalculate the Figure 1 MODIS series for a local 2003-2023 preview."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-modis-2003-mpl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/ginseng15/task2/script-01/compound")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.stats import linregress
from utils import piecewise_linear_fit

HERE = Path(__file__).resolve().parent
A = HERE.parent
DATA = Path("/geodata1/MODIS/monthly_aod550_combined")
MASK = Path("/metdata3/ginseng15/ERA5.landseamask.nc")
OLD = A / "aod_land_sensitivity_20261021/annual_aod.csv"


def main():
    protected = [OLD, A / "main_paper_preflight_20261105/project/figures/main/fig01_observed.pdf"]
    protected += list((A / "main_paper_preflight_20261105/project").glob("*.tex"))
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    with xr.open_dataset(MASK) as ds:
        lsm = ds["lsm"].squeeze().rename({"latitude": "lat", "longitude": "lon"})
        lsm = lsm.sel(lat=slice(54, 19), lon=slice(94, 134)).load().sortby("lat")

    rows, coverage = [], []
    for year in range(2003, 2024):
        with xr.open_dataset(DATA / f"modis_aod550_{year}.nc") as ds:
            da = ds["aod550"].sel(lat=slice(20, 53), lon=slice(95, 133))
            da = da.where(da.time.dt.month.isin([6, 7, 8]), drop=True).load()
        np.testing.assert_array_equal(da.time.dt.month.values, [6, 7, 8])
        land = lsm.sel(lat=da.lat.values, lon=da.lon.values, method="nearest").values > .5
        mask = xr.DataArray(land, coords={"lat": da.lat, "lon": da.lon}, dims=("lat", "lon"))
        field = da.where(mask)
        monthly = field.weighted(np.cos(np.deg2rad(da.lat))).mean(["lat", "lon"], skipna=True)
        assert np.isfinite(monthly.values).all(), year
        value = float(monthly.mean("time", skipna=True))
        # Independently verify the existing monthly-first weighting convention.
        arr = da.transpose("time", "lat", "lon").values
        valid = np.isfinite(arr) & land[None, :, :]
        weights = np.cos(np.deg2rad(da.lat.values.astype(float)))[None, :, None] * land
        check = (np.sum(np.where(valid, arr, 0) * weights, axis=(1, 2)) /
                 np.sum(valid * weights, axis=(1, 2))).mean()
        np.testing.assert_allclose(value, check, atol=5e-7, rtol=0)
        rows.append(dict(dataset="MODIS", mask="land", year=year, aod=value))
        coverage.append(dict(year=year, land_grid_count=int(land.sum()),
                             monthly_land_valid_fraction=(valid.sum(axis=(1, 2))/land.sum()).tolist(),
                             monthly_land_mean=monthly.values.tolist()))
        print(f"MODIS {year}: {value:.8f}", flush=True)

    with OLD.open() as stream:
        old = {int(r["year"]): float(r["aod"]) for r in csv.DictReader(stream)
               if r["dataset"] == "MODIS" and r["mask"] == "land"}
    errors = [abs(r["aod"]-old[r["year"]]) for r in rows if r["year"] in old]
    assert max(errors) < 5e-7, max(errors)
    years = np.array([r["year"] for r in rows])
    values = np.array([r["aod"] for r in rows])
    fit = piecewise_linear_fit(years, values)
    # Recheck the fitted values and SSR using the hinge parameterization.
    design = np.column_stack([np.ones(len(years)), years-fit["T"], np.maximum(years-fit["T"], 0)])
    coef = np.linalg.lstsq(design, values, rcond=None)[0]
    predicted = design @ coef
    np.testing.assert_allclose(np.sum((values-predicted)**2), fit["ssr"], atol=1e-13)
    later = years >= 2011
    trend = linregress(years[later], values[later])
    result = dict(period=[2003, 2023], region=dict(lat=[20, 53], lon=[95, 133]),
                  land_mask=str(MASK), land_threshold=.5,
                  averaging="cos(latitude)-weighted valid land mean each month, then equal JJA mean",
                  source=str(DATA), collection="6.1", source_variable="aod550",
                  source_sds="AOD_550_Dark_Target_Deep_Blue_Combined_Mean_Mean",
                  satellite_combination="valid Terra/Aqua mean per grid cell and month",
                  break_year=fit["T"], approximate_break_ci95=fit["T_ci95"],
                  break_candidates=[min(fit["ssr_profile"]), max(fit["ssr_profile"])],
                  ci_method="SSR <= SSR_min + 3.841 * SSR_min / (n-3), matching existing method",
                  pre_break_per_decade=10*fit["b1"], post_break_per_decade=10*fit["b2"],
                  fitted_intercept=fit["a"], ssr_profile=fit["ssr_profile"],
                  linear_2011_2023_per_decade=10*trend.slope,
                  maximum_overlap_error_2005_2023=max(errors), coverage=coverage,
                  preview_only=True, manuscript_unchanged=True)
    with (HERE / "annual_aod.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "mask", "year", "aod"])
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "calculation.json").write_text(json.dumps(result, indent=2)+"\n")

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(9.3, 4.3))
        lo, hi = fit["T_ci95"]
        ax.axvspan(lo, hi, color="#CBD8E5", alpha=.45, lw=0, label="Approximate 95% breakpoint interval")
        ax.plot(years, values, "o-", color="#1E90FF", lw=2.2, ms=4.5, label="MODIS Terra+Aqua")
        ax.plot(years, predicted, "--", color="#263746", lw=1.9, label="Continuous piecewise linear fit")
        ax.axvline(fit["T"], color="#263746", lw=1, ls=":")
        ax.set(xlim=(2002.6, 2023.4), xticks=[2003, 2007, 2011, 2015, 2019, 2023],
               ylim=(.18, .49), yticks=[.2, .25, .3, .35, .4, .45], xlabel="Year",
               ylabel="JJA AOD at 550 nm", title="East Asian land-mean MODIS AOD, 2003-2023")
        ax.text(.98, .94, f"Fitted breakpoint {fit['T']}\nApproximate 95% interval {lo}-{hi}",
                transform=ax.transAxes, va="top", ha="right", fontsize=10)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(HERE / f"modis_2003_breakpoint.{suffix}", dpi=200, bbox_inches="tight")
        plt.close(fig)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items())
    print(json.dumps({k:v for k,v in result.items() if k not in ["coverage", "ssr_profile"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

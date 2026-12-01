"""Paired 2035-2049 RAMIP trend tests for the two variables in Fig. 2c."""
import json
from pathlib import Path
import sys

from netCDF4 import Dataset
import numpy as np
from scipy.stats import ttest_1samp
import xarray as xr

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
REVISION = ANALYSIS / "feedback_followup_20261019/ramip_figure_revision"
sys.path.insert(0, str(REVISION))
from compute_revision import EXPS, RAW, make_target_ds, regrid_one
from paired_statistics import monthly_slopes, pair_indices


def temperature_slopes(model, experiment):
    path = RAW / "cache_jja" / model / f"{experiment}_ensemble_tas_jja.nc"
    with Dataset(path) as ds:
        assert (ds.model, ds.experiment, ds.units) == (model, experiment, "K")
        assert ds["tas"].dimensions == ("member", "year", "month", "lat", "lon")
        years, months = ds["year"][20:35], ds["month"][:]
        members = ds.members.split(",")
        assert len(members) == 10
        slopes = [monthly_slopes(np.ma.filled(ds["tas"][i,20:35], np.nan), years, months)
                  for i in range(len(members))]
        coords = {key: np.array(ds[key][:]) for key in ("lat", "lon")}
    return members, np.stack(slopes), coords


def main():
    pairings = json.loads((REVISION / "statistics.json").read_text())["pairings"]
    assert len(pairings) == 9
    with np.load(REVISION / "paired_humidity_map.npz") as saved:
        lat, lon = saved["lat"], saved["lon"]
        q = saved["paired_slopes"]
        assert q.shape == (90, len(lat), len(lon))
        q_p = ttest_1samp(q, 0, axis=0).pvalue
        np.testing.assert_allclose(q_p, saved["p"], rtol=1e-12, atol=1e-14)
    target = make_target_ds(lat, lon)
    differences = []
    for model, expected_pairs in pairings.items():
        ctrl_ids, ctrl, coords = temperature_slopes(model, EXPS[0])
        case_ids, case, case_coords = temperature_slopes(model, EXPS[1])
        for key in coords:
            np.testing.assert_allclose(coords[key], case_coords[key], atol=1e-10, rtol=0)
        ci, ei = pair_indices(model, ctrl_ids, case_ids)
        assert [[ctrl_ids[i], case_ids[j]] for i, j in zip(ci, ei)] == expected_pairs
        field = xr.Dataset({"trend": (("pair", "lat", "lon"), case[ei]-ctrl[ci])}, coords=coords)
        regridded = regrid_one(field, target)["trend"].values
        with Dataset(RAW / "regrid_2deg" / f"{model}_tas_beta_forced_w2035-2049_2deg_raw.nc") as old:
            np.testing.assert_allclose(regridded.mean(0), old["beta"][:], rtol=0, atol=1e-5)
        differences.append(regridded)
        print(model, "10 pairs verified", flush=True)
    t = np.concatenate(differences)
    assert t.shape == q.shape
    t_p = ttest_1samp(t, 0, axis=0).pvalue
    with np.load(ANALYSIS / "physical_units_figures_20261021/fig2/physical_fields.npz") as fields:
        for actual, key in [(lon, "longitude"), (lat, "latitude")]:
            np.testing.assert_array_equal(actual, fields[key])
        np.testing.assert_allclose(t.mean(0)*10, fields["temperature_K_decade"], atol=5e-5, rtol=0)
        np.testing.assert_allclose(q.mean(0)*10000, fields["humidity_gkg_decade"], atol=1e-4, rtol=0)
        np.testing.assert_array_equal(fields["land"] & (q_p < .1), fields["humidity_significant"])
    np.savez_compressed(HERE / "ramip_paired_pvalues.npz", lat=lat, lon=lon, t=t_p, q=q_p)


if __name__ == "__main__":
    main()

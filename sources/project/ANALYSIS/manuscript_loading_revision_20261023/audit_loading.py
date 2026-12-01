"""Reproduce current JJA column-loading statistics from validated monthly fields."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "ANALYSIS/research_reanalysis_20260921"
METRICS = ("loading_bc_mg_m2", "loading_so4_mg_m2", "loading_so2_mg_m2")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    index_path = MODEL / "01_data_qc/cache_index.json"
    index = json.loads(index_path.read_text())
    entries = [r for r in index["entries"] if r["experiment"] in ("CTRLNS", "BCSO2")]
    assert len(entries) == 40
    grims = json.loads((MODEL / "01_data_qc/grims_cache_index.json").read_text())
    land_path = Path(next(r for r in grims["entries"] if r["experiment"] == "CTRLNS" and r["year"] == 2015)["path"])
    with np.load(land_path, allow_pickle=False) as cache:
        land = cache["land"].astype(bool)
        land_lat, land_lon = cache["lat"], cache["lon"]
    protected = {str(Path(r["path"])): sha(Path(r["path"])) for r in entries}
    protected[str(land_path)] = sha(land_path)
    summary_path = MODEL / "02_chem_radiation/chemistry_summary.csv"
    protected[str(summary_path)] = sha(summary_path)
    expected = {(r["metric"], r["region"]): r for r in csv.DictReader(summary_path.open())
                if r["season"] == "JJA" and r["contrast"] == "BCSO2-CTRLNS"}
    values = {}
    for entry in entries:
        case, year = entry["experiment"], entry["year"]
        with np.load(entry["path"], allow_pickle=False) as cache:
            meta = json.loads(str(cache["metadata_json"]))
            assert meta["case"]["experiment"] == case and int(cache["year"]) == year
            if case == "BCSO2":
                assert "design_20260911" in meta["case"]["bpch_root"]
            np.testing.assert_allclose(cache["lat"], land_lat, atol=2e-6, rtol=0)
            np.testing.assert_array_equal(cache["lon"], land_lon)
            lon, lat = np.meshgrid(cache["lon"], cache["lat"])
            ea = (lat >= 20) & (lat <= 53) & (lon >= 95) & (lon <= 133) & land
            assert ea.sum() == 274
            weights = np.cos(np.deg2rad(lat.astype(float)))
            masks = {"global": np.ones(ea.shape, bool), "ea_land": ea}
            months = np.isin(cache["months"], (6, 7, 8))
            assert months.sum() == 3
            for metric in METRICS:
                field = cache[metric][months].astype(float).mean(axis=0).astype(np.float32).astype(float)
                assert field.shape == (94, 192) and np.isfinite(field).all()
                for region, mask in masks.items():
                    values[case, year, metric, region] = float(np.sum(field[mask] * weights[mask]) / weights[mask].sum())
    rows = []
    for metric in METRICS:
        for region in ("global", "ea_land"):
            ctl = np.array([values["CTRLNS", y, metric, region] for y in range(2015, 2035)])
            case = np.array([values["BCSO2", y, metric, region] for y in range(2015, 2035)])
            test = stats.ttest_ind(case, ctl, equal_var=False)
            ci = test.confidence_interval()
            row = dict(metric=metric, region=region, season="JJA", years="2015-2034",
                       unit="mg species m-2", reference_mean=float(ctl.mean()), case_mean=float(case.mean()),
                       difference=float(case.mean() - ctl.mean()),
                       relative_percent=float(100 * (case.mean() - ctl.mean()) / ctl.mean()),
                       ci95_low=float(ci.low), ci95_high=float(ci.high), p=float(test.pvalue))
            for key in ("reference_mean", "case_mean", "difference", "relative_percent", "ci95_low", "ci95_high", "p"):
                np.testing.assert_allclose(row[key], float(expected[metric, region][key]), rtol=1e-10, atol=1e-12)
            rows.append(row)
    assert protected == {p: sha(Path(p)) for p in protected}
    with (HERE / "loading_scale.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status="PASS", source_files_sha256=protected, current_design_confirmed=True,
                  input_files_unchanged=True, years=20, monthly_files=40,
                  method="Monthly column-mass fields; equal JJA months and cosine-latitude spatial means; ratio of experiment and CTL 20-year means",
                  definition="Column mass per unit area, reconstructed from monthly mean mixing ratio and monthly mean air mass; sulfate is SO4 mass and excludes NH4 and NO3; SO2 is a gas precursor",
                  matches_previously_validated_statistics=True, rows=rows)
    (HERE / "loading_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "rows": rows}, indent=2))


if __name__ == "__main__":
    main()

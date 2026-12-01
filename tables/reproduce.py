"""Calculate the supplementary table entries and manuscript diagnostics from local inputs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sources/task2/script-01/compound"))
from utils import piecewise_linear_fit


def rows(path, delimiter=","):
    with path.open() as fp:
        return list(csv.DictReader(fp, delimiter=delimiter))


def table_s3_rows():
    metrics = (
        "tas", "huss", "rh", "aod550_total", "aod550_bc", "aod550_so4",
        "irf_toa", "atmabs", "irf_sfc", "swnet", "lwnet", "hfss", "hfls",
        "evpr", "clear", "cre", "tcld", "lcld",
    )
    cases = ("CO2", "BCSO2", "BCSO2_SST", "BC", "SO2")
    for metric in metrics:
        for case in cases:
            if case == "BCSO2_SST" and metric in ("clear", "cre"):
                continue
            yield metric, case


def samples(inputs):
    annual = defaultdict(dict)
    for r in rows(inputs / "regional_annual.csv"):
        key = r["metric"], r["experiment"], r["region"]
        year = int(r["year"])
        assert year not in annual[key]
        annual[key][year] = float(r["value"])
    months = defaultdict(dict)
    for r in rows(inputs / "cloud_monthly.csv"):
        k = r["metric"], r["experiment"], int(r["year"])
        m = int(r["month"])
        assert m not in months[k]
        months[k][m] = float(r["value"])
    for (metric, case, year), values in months.items():
        assert sorted(values) == [6, 7, 8]
        annual[metric, case, "ea_land"][year] = np.mean(list(values.values()))
    for key, values in annual.items():
        assert sorted(values) == list(range(2015, 2035)), key
    return {
        key: np.array([values[y] for y in sorted(values)])
        for key, values in annual.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="Complete analysis input directory.")
    args = parser.parse_args()
    inputs = args.inputs
    figure_data = inputs / "figure_data/project/ANALYSIS"
    records = []

    def record(section, metric, group, value):
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite estimate for {section}, {metric}, {group}")
        records.append([section, metric, group, float(value)])

    annual = samples(inputs)

    def contrast(key, case, control="CTRLNS"):
        a, b = [annual[key, c, "ea_land"] for c in (case, control)]
        test = stats.ttest_ind(a, b, equal_var=False)
        ci = test.confidence_interval()
        return (a.mean() - b.mean(), ci.low, ci.high, test.pvalue)

    for key, case in table_s3_rows():
        mean, low, high, p = contrast(key, case)
        for name, value in zip(("mean", "lower", "upper"), (mean, low, high)):
            record("S3a-d", key + "/" + name, case, value)
        record("S3a-d", key + "/bold", case, int(p < 0.05))

    for region in ("global", "ea_land"):
        for key in ("loading_bc_mg_m2", "loading_so4_mg_m2", "loading_so2_mg_m2"):
            ctl, case = [annual[key, c, region].mean() for c in ("CTRLNS", "BCSO2")]
            for name, value in zip(("CTL", "BCSO2", "percent"), (ctl, case, 100 * (case / ctl - 1))):
                record("S3e", key + "/" + name, region, value)

    for key, case, ctl, quantities in (
        ("huss", "SO2", "BC", ("mean", "lower", "upper", "p")),
        ("evpr", "BCSO2_SST", "BCSO2", ("mean", "lower", "upper")),
        ("swnet", "BCSO2", "CO2", ("p",)),
        ("hfss", "BCSO2", "CO2", ("p",)),
    ):
        values = dict(zip(("mean", "lower", "upper", "p"), contrast(key, case, ctl)))
        for name in quantities:
            record("S3 caption", key + "/" + name, case + " minus " + ctl, values[name])
    with np.load(
        figure_data / "physical_units_figures_20261021/fig1/fig01_physical_trends.npz"
    ) as ds:
        lat, lon = ds["latitude"][:, None], ds["longitude"][None, :]
        valid = (lat >= 20) & (lat <= 53) & (lon >= 95) & (lon <= 133)
        keys = ("bt1", "bt2", "bm1", "bm2")
        for k in keys:
            valid &= np.isfinite(ds[k])
        w = np.broadcast_to(np.cos(np.deg2rad(lat)), valid.shape)[valid]
        record("S1a", "common cells", "EA", valid.sum())
        for k in keys:
            record("S1a", "land-mean trend", k, np.average(ds[k][valid], weights=w))
        for label, condition in (
            ("hot-dry", (ds["bt1"] > 0) & (ds["bm1"] < 0)),
            ("hot-humid", (ds["bt2"] > 0) & (ds["bm2"] > 0)),
        ):
            record("S1a", "unweighted percent", label, 100 * np.mean(condition[valid]))
    series = rows(figure_data / "modis_2003_preview_20261113/annual_aod.csv")
    years = np.array([int(r["year"]) for r in series])
    vals = np.array([float(r["aod"]) for r in series])
    np.testing.assert_array_equal(years, np.arange(2003, 2024))
    fit = piecewise_linear_fit(years, vals)
    for k, v in zip(("break", "lower", "upper"), (fit["T"], *fit["T_ci95"])):
        record("S1b", k, "MODIS", v)
    record("S1b", "trend", "MODIS",
           10 * stats.linregress(years[years >= 2011], vals[years >= 2011]).slope)
    # Fig. 2b uses per-cell seasonal means. Fig. 1c uses monthly land means.
    path = figure_data / "wrapup/subtasks/aod_land_comparison_811fee0/aod_yearly_comparison.csv"
    anomalies = {
        int(r["year"]): float(r["value"])
        for r in rows(path)
        if r["dataset"] == "MODIS" and r["mask"] == "land"
    }
    record(
        "S1b",
        "2019-2023 minus 2010",
        "MODIS",
        np.mean([anomalies[y] for y in range(2019, 2024)]),
    )
    record("Fig. 1c", "2019-2023 minus 2010", "MODIS",
           vals[years >= 2019].mean() - vals[years == 2010].item())
    aod = defaultdict(list)
    for r in rows(
        figure_data / "wrapup/subtasks/aod_land_comparison_811fee0/ramip_per_model.csv"
    ):
        if r["mask"] == "land" and 2035 <= int(r["year"]) <= 2049:
            aod[r["model"]].append(float(r["forced_AOD"]))
    assert len(aod) == 9 and all(len(v) == 15 for v in aod.values())
    record(
        "S1b",
        "2035-2049",
        "RAMIP",
        np.mean([np.mean(v) for v in aod.values()]),
    )
    members = rows(figure_data / "feedback_followup_20261019/A1/member_metrics.csv")
    trend_models = {}
    for metric, key, scale in (
        ("t", "delta_beta", 10), ("q", "delta_beta", 10),
        ("t", "delta_mu", 1), ("q", "delta_mu", 1),
    ):
        models = defaultdict(list)
        for r in members:
            if r["metric"] == metric:
                models[r["model"]].append(float(r[key]) * scale)
        assert len(models) == 9 and all(len(v) == 10 for v in models.values())
        m = np.array([np.mean(v) for v in models.values()])
        if key == "delta_beta":
            trend_models[metric] = {k for k, v in models.items() if np.mean(v) > 0}
        values = (
            m.mean(),
            m.std(ddof=1),
            (m > 0).sum(),
            stats.ttest_1samp(np.ravel(list(models.values())), 0).pvalue,
            stats.ttest_1samp(m, 0).pvalue,
        )
        names = ("mean", "SD", "positive", "paired p", "model p")
        if key == "delta_mu":
            names = names[:3]
        for name, value in zip(names, values):
            record("S1c", metric + "/" + key, name, value)
    record("Results", "positive T and q trends", "model count",
           len(trend_models["t"] & trend_models["q"]))
    for r in rows(figure_data / "manuscript_emission_scale_20261023/emission_scale.csv"):
        if r["period"] != "annual":
            continue
        fields = (
            "ctl_global_anthro",
            "ctl_mask_anthro",
            "reduction",
            "global_anthro_reduction_percent",
        )
        for field in fields:
            record("S2c", field, r["species"], float(r[field]))
    ramip_mmm, = (r for r in rows(inputs / "dsst_metrics_tos.csv") if r["model"] == "MMM")
    record("Methods", "EA ocean JJA SST", "8 models", float(ramip_mmm["ea_seas_jja"]))
    for sp in ("BC", "SO2"):
        emissions = {
            int(r["year"]): float(r["total_Tg"])
            for r in rows(inputs / "emissions_timeseries.csv")
            if r["species"] == sp
            and r["period"] == "ANNUAL"
            and r["region"] == "GRIMS_MASK"
        }
        record(
            "Methods",
            "CEDS change (%)",
            sp,
            100 * (emissions[2023] / emissions[2011] - 1),
        )
    with np.load(figure_data / "part1_compound/fig4panel_data.npz") as ds:
        years = ds["yr_hh"]
        for first, last in ((1999, 2011), (2011, 2023)):
            record(
                "Results",
                "hot-humid months per JJA",
                f"{first}-{last}",
                ds["ts_hh"][(years >= first) & (years <= last)].mean(),
            )
    record(
        "Results",
        "absorption AOD at 533 nm",
        "BC",
        contrast("aaod", "BC")[0],
    )
    decomposition = defaultdict(list)
    for r in rows(
        figure_data
        / "research_reanalysis_20260921/03_climate_response/humidity_decomposition_annual.csv"
    ):
        if r["region"] == "ea_land" and r["contrast"] in ("BC-CTRLNS", "SO2-CTRLNS"):
            decomposition[r["contrast"], r["component"]].append(float(r["value"]))
    for case in ("BC", "SO2"):
        terms = {
            k: np.mean(v)
            for (c, k), v in decomposition.items()
            if c == case + "-CTRLNS"
        }
        assert all(
            len(v) == 20 for (c, _), v in decomposition.items() if c == case + "-CTRLNS"
        )
        np.testing.assert_allclose(
            terms["total"],
            sum(
                terms[k]
                for k in ("temperature", "relative_humidity", "pressure", "residual")
            ),
            atol=1e-10,
        )
        for k, v in terms.items():
            record("Results", "q decomposition/" + k, case, v)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as fp:
        writer = csv.writer(fp, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ("location", "quantity", "group", "computed")
        )
        writer.writerows(records)
    print(f"{len(records)} estimates written to {args.output}")


if __name__ == "__main__":
    main()

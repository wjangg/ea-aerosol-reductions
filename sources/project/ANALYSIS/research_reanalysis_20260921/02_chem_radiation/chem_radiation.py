#!/usr/bin/env python3
"""Session 2 chemistry, absorption, and radiation analysis for six GRIMs runs."""

import argparse
import calendar
import csv
import hashlib
import json
import math
import os
import struct
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-session2-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy import stats


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QC = HERE.parent / "01_data_qc"
OLD = ROOT / "ANALYSIS/figure_list_refresh_20260916"
YEARS = tuple(range(2015, 2035))
JJA = (6, 7, 8)
EXPERIMENTS = ("CTRLNS", "BCSO2", "CO2", "BC", "SO2", "BCSO2_SST")
SPECIES_CASES = ("BC", "SO2", "BCSO2")
PAPER = {
    "CTRLNS": "CTL",
    "BCSO2": "BC+SO2",
    "CO2": "CO2",
    "BC": "BC",
    "SO2": "SO2",
    "BCSO2_SST": "BC+SO2+SST",
}
CHEMISTRY = {
    "aod550_total": ("AOD550 total", "1"),
    "aod550_bc": ("BC AOD550", "1"),
    "aod550_so4": ("sulfate AOD550", "1"),
    "loading_bc_mg_m2": ("BC loading", "mg m-2"),
    "loading_so2_mg_m2": ("SO2 loading", "mg SO2 m-2"),
    "loading_so4_mg_m2": ("SO4 loading", "mg SO4 m-2"),
}
RADIATION = {
    "aaod": ("AAOD at 533 nm", "1"),
    "irf_toa": ("aerosol SW IRF at TOA", "W m-2"),
    "irf_sfc": ("aerosol SW IRF at surface", "W m-2"),
    "atmabs": ("aerosol atmospheric SW absorption", "W m-2"),
    "swnet_total": ("total surface net SW", "W m-2"),
    "lwnet_total": ("total surface net LW", "W m-2"),
}
CONTRASTS = {
    "BCSO2-CTRLNS": ("BCSO2", "CTRLNS"),
    "CO2-CTRLNS": ("CO2", "CTRLNS"),
    "BC-CTRLNS": ("BC", "CTRLNS"),
    "SO2-CTRLNS": ("SO2", "CTRLNS"),
    "BCSO2_SST-CTRLNS": ("BCSO2_SST", "CTRLNS"),
    "BCSO2-CO2": ("BCSO2", "CO2"),
    "BCSO2_SST-BCSO2": ("BCSO2_SST", "BCSO2"),
    "BC-SO2": ("BC", "SO2"),
}
SUMMARY_FIELDS = (
    "metric",
    "unit",
    "region",
    "season",
    "weighting",
    "contrast",
    "n_case",
    "n_reference",
    "case_mean",
    "reference_mean",
    "difference",
    "relative_percent",
    "ci95_low",
    "ci95_high",
    "p",
    "method",
    "provenance_scope",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def period_map(months, month_days, weighting):
    months = np.asarray(months, float)
    if weighting == "equal":
        return months.mean(axis=0)
    if weighting == "days":
        return np.average(months, axis=0, weights=np.asarray(month_days, float))
    raise ValueError(f"Unsupported temporal weighting: {weighting}")


def area_mean(field, weights, mask):
    field = np.asarray(field, float)
    weights = np.asarray(weights, float)
    mask = np.asarray(mask, bool)
    if field.shape != mask.shape or weights.shape != mask.shape or not mask.any():
        raise ValueError("field, weights, and nonempty mask must have the same shape")
    selected = np.isfinite(field) & np.isfinite(weights) & mask
    if selected.sum() != mask.sum() or np.any(weights[selected] <= 0):
        raise ValueError("selected field or weights are invalid")
    return float(np.sum(field[selected] * weights[selected]) / np.sum(weights[selected]))


def absorption_fields(aod, ssa, irf_toa, irf_sfc):
    aod = np.asarray(aod, float)
    ssa = np.asarray(ssa, float)
    irf_toa = np.asarray(irf_toa, float)
    irf_sfc = np.asarray(irf_sfc, float)
    if aod.shape != ssa.shape or aod.ndim != 3:
        raise ValueError("AEROPROP AOD and SSA must have identical level/grid shapes")
    if irf_toa.shape != irf_sfc.shape or irf_toa.shape != aod.shape[-2:]:
        raise ValueError("AEROSWRF TOA/surface grids must match AEROPROP grids")
    if not all(np.isfinite(value).all() for value in (aod, ssa, irf_toa, irf_sfc)):
        raise ValueError("absorption inputs contain nonfinite values")
    return {
        "aaod": np.sum(aod * (1.0 - ssa), axis=0),
        "irf_toa": irf_toa,
        "irf_sfc": irf_sfc,
        "atmabs": irf_toa - irf_sfc,
    }


def welch_difference(case, reference):
    case = np.asarray(case, float)
    reference = np.asarray(reference, float)
    if case.ndim != 1 or reference.ndim != 1 or len(case) < 2 or len(reference) < 2:
        raise ValueError("Welch samples must be one-dimensional with n >= 2")
    difference = float(case.mean() - reference.mean())
    v_case = float(case.var(ddof=1) / len(case))
    v_reference = float(reference.var(ddof=1) / len(reference))
    se2 = v_case + v_reference
    if se2 == 0:
        return {
            "difference": difference,
            "ci95_low": difference,
            "ci95_high": difference,
            "p": 1.0 if difference == 0 else 0.0,
            "df": math.inf,
        }
    df = se2**2 / (v_case**2 / (len(case) - 1) + v_reference**2 / (len(reference) - 1))
    half = float(stats.t.ppf(0.975, df) * math.sqrt(se2))
    p = float(2.0 * stats.t.sf(abs(difference / math.sqrt(se2)), df))
    return {
        "difference": difference,
        "ci95_low": difference - half,
        "ci95_high": difference + half,
        "p": p,
        "df": float(df),
    }


def linear_contrast(series, coefficients):
    arrays = {key: np.asarray(series[key], float) for key in coefficients}
    if any(value.ndim != 1 or len(value) < 2 for value in arrays.values()):
        raise ValueError("contrast samples must be one-dimensional with n >= 2")
    difference = float(sum(coefficients[key] * arrays[key].mean() for key in coefficients))
    terms = {
        key: coefficients[key] ** 2 * arrays[key].var(ddof=1) / len(arrays[key])
        for key in coefficients
    }
    se2 = float(sum(terms.values()))
    if se2 == 0:
        df = math.inf
        half = 0.0
        p = 1.0 if difference == 0 else 0.0
    else:
        denominator = sum(terms[key] ** 2 / (len(arrays[key]) - 1) for key in coefficients)
        df = se2**2 / denominator
        half = float(stats.t.ppf(0.975, df) * math.sqrt(se2))
        p = float(2.0 * stats.t.sf(abs(difference / math.sqrt(se2)), df))
    return {
        "difference": difference,
        "ci95_low": difference - half,
        "ci95_high": difference + half,
        "p": p,
        "df": float(df),
        "n_by_experiment": ";".join(f"{key}:{len(arrays[key])}" for key in coefficients),
    }


def relative_change(case, reference):
    if abs(reference) <= 1e-12:
        return None
    return 100.0 * (case / reference - 1.0)


def metric_relative_change(metric, case, reference):
    if metric not in set(CHEMISTRY) | {"aaod", "atmabs"}:
        return None
    return relative_change(case, reference)


def change_check_status(p):
    return "STATISTICALLY_DETECTED" if p < 0.05 else "NOT_DETECTED_NOT_EQUIVALENCE"


def to_nc_grid(field):
    field = np.asarray(field)
    return np.roll(field[..., ::-1, :], field.shape[-1] // 2, axis=-1)


def grid_masks(lat, lon, land, reduction):
    lon2, lat2 = np.meshgrid(np.asarray(lon, float), np.asarray(lat, float))
    ea_all = (lat2 >= 20) & (lat2 <= 53) & (lon2 >= 95) & (lon2 <= 133)
    return {
        "global": np.ones_like(ea_all, bool),
        "ea_all": ea_all,
        "ea_land": ea_all & np.asarray(land, bool),
        "reduction": np.asarray(reduction, bool),
    }


def _record(stream, path, eof=False):
    marker = stream.read(4)
    if eof and not marker:
        return None
    if len(marker) != 4:
        raise ValueError(f"Truncated BPCH marker: {path}")
    count = struct.unpack(">i", marker)[0]
    payload = stream.read(count)
    if len(payload) != count or stream.read(4) != marker:
        raise ValueError(f"Corrupt BPCH record: {path}")
    return payload


def _skip_record(stream, path):
    marker = stream.read(4)
    if len(marker) != 4:
        raise ValueError(f"Truncated BPCH data marker: {path}")
    count = struct.unpack(">i", marker)[0]
    stream.seek(count, 1)
    if stream.read(4) != marker:
        raise ValueError(f"Corrupt BPCH data record: {path}")


def read_bpch_radiation(path, year, month):
    path = Path(path)
    wanted = {("AEROSWRF", 2), ("AEROSWRF", 3), ("AEROPROP", 1), ("AEROPROP", 2)}
    values = {}
    metadata = {}
    expected = (
        np.datetime64(f"{year:04d}-{month:02d}-01") - np.datetime64("1985-01-01")
    ).astype("timedelta64[h]").astype(int)
    before = path.stat()
    with path.open("rb") as stream:
        if not _record(stream, path).startswith(b"CTM bin 02") or len(_record(stream, path)) != 80:
            raise ValueError(f"Unsupported BPCH: {path}")
        while True:
            grid_header = _record(stream, path, eof=True)
            if grid_header is None:
                break
            if len(grid_header) != 36:
                raise ValueError(f"Unexpected BPCH grid header: {path}")
            model, dx, dy, half, center = struct.unpack(">20s2f2i", grid_header)
            if not (
                model.strip().startswith(b"GRIMS")
                and dx == 1.875
                and abs(dy - 180 / 94) < 1e-6
                and (half, center) == (0, 1)
            ):
                raise ValueError(f"Unexpected BPCH grid: {path}")
            header = _record(stream, path)
            if len(header) != 168:
                raise ValueError(f"Unexpected BPCH variable header: {path}")
            key = (header[:40].decode().strip(), struct.unpack(">i", header[40:44])[0])
            unit = header[44:84].decode().strip()
            t0, t1 = struct.unpack(">2d", header[84:100])
            ni, nj, nl, ii, jj, ll, skip = struct.unpack(">7i", header[140:168])
            if t0 != expected or t1 - t0 != calendar.monthrange(year, month)[1] * 24:
                raise ValueError(f"Unexpected BPCH time: {path} {key}")
            if key not in wanted:
                _skip_record(stream, path)
                continue
            raw = _record(stream, path)
            if (ni, nj, ii, jj, ll) != (192, 94, 1, 1, 1) or skip != len(raw) + 8:
                raise ValueError(f"Unexpected BPCH diagnostic grid: {path} {key}")
            if key in values:
                raise ValueError(f"Duplicate BPCH diagnostic: {path} {key}")
            values[key] = np.frombuffer(raw, ">f4").reshape(nl, nj, ni).astype(float)
            metadata[f"{key[0]}:{key[1]}"] = {"unit": unit, "levels": nl}
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"BPCH changed while reading: {path}")
    if set(values) != wanted:
        raise ValueError(f"Missing radiation diagnostics: {path} {wanted - set(values)}")
    if metadata != {
        "AEROPROP:1": {"unit": "unitless", "levels": 47},
        "AEROPROP:2": {"unit": "unitless", "levels": 47},
        "AEROSWRF:2": {"unit": "W/m2", "levels": 1},
        "AEROSWRF:3": {"unit": "W/m2", "levels": 1},
    }:
        raise ValueError(f"Unexpected radiation metadata: {path} {metadata}")
    fields = absorption_fields(
        values[("AEROPROP", 1)],
        values[("AEROPROP", 2)],
        values[("AEROSWRF", 2)].sum(axis=0),
        values[("AEROSWRF", 3)].sum(axis=0),
    )
    transformed = {key: to_nc_grid(value) for key, value in fields.items()}
    if not all(np.isfinite(value).all() for value in transformed.values()):
        raise ValueError(f"Nonfinite radiation diagnostic: {path}")
    return transformed, metadata, {"bytes": before.st_size, "mtime_ns": before.st_mtime_ns}


def load_registry():
    registry = json.loads((QC / "source_registry.json").read_text())
    records = {row["internal_experiment"]: row for row in registry["records"]}
    if set(records) != set(EXPERIMENTS):
        raise RuntimeError("source registry experiment set changed")
    return records


def load_cache_entries(filename, required_status=None):
    document = json.loads((QC / filename).read_text())
    entries = document["entries"]
    selected = {(row["experiment"], int(row["year"])): row for row in entries}
    if len(selected) != 120 or set(selected) != {(case, year) for case in EXPERIMENTS for year in YEARS}:
        raise RuntimeError(f"{filename} does not contain one entry per experiment-year")
    if required_status is not None and any(row["status"] != required_status for row in entries):
        raise RuntimeError(f"{filename} contains unavailable entries")
    if not all(Path(row["path"]).is_file() for row in entries):
        raise RuntimeError(f"{filename} references a missing cache")
    return document, selected


def build_absorption_cache(registry):
    output = HERE / "absorption_radiation_jja.npz"
    manifest_path = HERE / "absorption_radiation_manifest.json"
    stored = {"years": np.asarray(YEARS, dtype=np.int16)}
    sources = []
    samples = []
    common_metadata = None
    for case in EXPERIMENTS:
        yearly = defaultdict(list)
        root = Path(registry[case]["current_input_root"])
        for year in YEARS:
            monthly = defaultdict(list)
            for month in JJA:
                path = root / str(year) / f"ctm.bpch.{year}{month:02d}0100"
                fields, metadata, stamp = read_bpch_radiation(path, year, month)
                common_metadata = metadata if common_metadata is None else common_metadata
                if metadata != common_metadata:
                    raise ValueError(f"BPCH diagnostic metadata changed: {path}")
                sources.append({"experiment": case, "year": year, "month": month, "path": str(path), **stamp})
                for key, field in fields.items():
                    monthly[key].append(field)
                if year == 2015:
                    samples.append(
                        {
                            "experiment": case,
                            "year": year,
                            "month": month,
                            "lat_index": 26,
                            "lon_index": 62,
                            **{key: float(value[26, 62]) for key, value in fields.items()},
                        }
                    )
            for key in RADIATION:
                if key in monthly:
                    yearly[key].append(period_map(monthly[key], [30, 31, 31], "equal").astype(np.float32))
        for key, values in yearly.items():
            stored[f"{case}_{key}"] = np.stack(values)
        print(f"absorption/radiation {case}: 20 JJA years", flush=True)
    np.savez_compressed(output, **stored)
    representative_hashes = []
    for case in EXPERIMENTS:
        path = Path(registry[case]["current_input_root"]) / "2015/ctm.bpch.2015070100"
        representative_hashes.append({"experiment": case, "path": str(path), "sha256": sha256(path)})
    manifest = {
        "method_version": "session2-absorption-radiation-jja-v1",
        "code_sha256": sha256(__file__),
        "cache_path": str(output),
        "cache_sha256": sha256(output),
        "years": list(YEARS),
        "months": list(JJA),
        "temporal_weighting": "equal monthly JJA mean",
        "grid_transform": "BPCH south-to-north/-180 start; latitude reversed once and longitude rolled +96 once",
        "diagnostics": common_metadata,
        "definitions": {
            "aaod": "sum over matched levels of AEROPROP:1 * (1 - AEROPROP:2)",
            "irf_toa": "vertical sum of AEROSWRF:2 (one level in current files)",
            "irf_sfc": "vertical sum of AEROSWRF:3 (one level in current files)",
            "atmabs": "AEROSWRF:2 - AEROSWRF:3",
        },
        "source_files": sources,
        "representative_sha256": representative_hashes,
        "raw_samples": samples,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return output, manifest


def validate_absorption_cache(registry):
    path = HERE / "absorption_radiation_jja.npz"
    manifest_path = HERE / "absorption_radiation_manifest.json"
    if not path.is_file() or not manifest_path.is_file():
        return build_absorption_cache(registry)
    manifest = json.loads(manifest_path.read_text())
    expected = {
        (case, year, month): Path(registry[case]["current_input_root"])
        / str(year)
        / f"ctm.bpch.{year}{month:02d}0100"
        for case in EXPERIMENTS
        for year in YEARS
        for month in JJA
    }
    listed = {(row["experiment"], row["year"], row["month"]): row for row in manifest["source_files"]}
    valid = manifest.get("method_version") == "session2-absorption-radiation-jja-v1" and set(listed) == set(expected)
    if valid:
        for key, source in expected.items():
            stamp = source.stat()
            row = listed[key]
            if row["path"] != str(source) or (row["bytes"], row["mtime_ns"]) != (stamp.st_size, stamp.st_mtime_ns):
                valid = False
                break
    if valid and sha256(path) == manifest.get("cache_sha256"):
        return path, manifest
    return build_absorption_cache(registry)


def load_maps(chem_entries, grims_entries, absorption_path):
    maps = {"JJA": {case: {} for case in EXPERIMENTS}, "annual": {case: {} for case in EXPERIMENTS}}
    legacy_jja = {case: {} for case in EXPERIMENTS}
    reference = None
    for case in EXPERIMENTS:
        chemistry = {period: defaultdict(list) for period in maps}
        chemistry_legacy = defaultdict(list)
        grims = defaultdict(list)
        for year in YEARS:
            with np.load(chem_entries[(case, year)]["path"], allow_pickle=False) as cache:
                if reference is None:
                    reference = {
                        "lat": cache["lat"].copy(),
                        "lon": cache["lon"].copy(),
                        "area": cache["grid_area_m2"].copy(),
                        "reduction": cache["east_asia_reduction_mask"].astype(bool),
                    }
                np.testing.assert_allclose(cache["lat"], reference["lat"], atol=2e-6, rtol=0)
                np.testing.assert_array_equal(cache["lon"], reference["lon"])
                np.testing.assert_allclose(cache["grid_area_m2"], reference["area"], rtol=1e-7)
                use = np.isin(cache["months"], JJA)
                for metric in CHEMISTRY:
                    values = cache[metric]
                    if values.shape != (12, 94, 192) or not np.isfinite(values).all():
                        raise ValueError(f"invalid chemistry cache field: {case} {year} {metric}")
                    chemistry["JJA"][metric].append(period_map(values[use], cache["month_days"][use], "equal"))
                    chemistry_legacy[metric].append(period_map(values[use], cache["month_days"][use], "days"))
                    chemistry["annual"][metric].append(period_map(values, cache["month_days"], "days"))
            with np.load(grims_entries[(case, year)]["path"], allow_pickle=False) as cache:
                use = np.isin(cache["months"], JJA)
                grims["swnet_total"].append(period_map(cache["rsds"][use] - cache["rsus"][use], cache["month_days"][use], "equal"))
                grims["lwnet_total"].append(period_map(cache["rlds"][use] - cache["rlus"][use], cache["month_days"][use], "equal"))
                if case == "CTRLNS" and year == 2015:
                    reference["land"] = cache["land"].astype(bool)
        for period in maps:
            for metric, values in chemistry[period].items():
                maps[period][case][metric] = np.stack(values).astype(np.float32)
        for metric, values in chemistry_legacy.items():
            legacy_jja[case][metric] = np.stack(values).astype(np.float32)
        for metric, values in grims.items():
            maps["JJA"][case][metric] = np.stack(values).astype(np.float32)
    with np.load(absorption_path, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["years"], YEARS)
        for case in EXPERIMENTS:
            for metric in ("aaod", "irf_toa", "irf_sfc", "atmabs"):
                field = cache[f"{case}_{metric}"]
                if field.shape != (20, 94, 192) or not np.isfinite(field).all():
                    raise ValueError(f"invalid absorption cache field: {case} {metric}")
                maps["JJA"][case][metric] = field.copy()
    masks = grid_masks(reference["lat"], reference["lon"], reference["land"], reference["reduction"])
    if int(masks["ea_all"].sum()) != 340 or int(masks["ea_land"].sum()) != 274 or int(masks["reduction"].sum()) != 418:
        raise RuntimeError("analysis mask cell counts changed")
    return maps, legacy_jja, reference, masks


def series_and_summaries(maps, reference, masks, registry):
    cos_weights = np.broadcast_to(np.cos(np.deg2rad(reference["lat"]))[:, None], (94, 192))
    area_weights = reference["area"]
    annual_rows = []
    series = {}
    for period in ("JJA", "annual"):
        metrics = CHEMISTRY if period == "annual" else {**CHEMISTRY, **RADIATION}
        spatial_weights = area_weights if period == "annual" else cos_weights
        weighting = "calendar-day monthly; native grid area" if period == "annual" else "equal JJA months; cos(latitude)"
        for case in EXPERIMENTS:
            for metric, (_, unit) in metrics.items():
                fields = maps[period][case][metric]
                for region, mask in masks.items():
                    values = np.array([area_mean(field, spatial_weights, mask) for field in fields])
                    series[(period, case, metric, region)] = values
                    for year, value in zip(YEARS, values):
                        annual_rows.append(
                            {
                                "experiment": case,
                                "paper_experiment": PAPER[case],
                                "run_id": registry[case]["run_id"],
                                "origin_server": registry[case]["origin_server"],
                                "year": year,
                                "metric": metric,
                                "unit": unit,
                                "region": region,
                                "season": period,
                                "weighting": weighting,
                                "value": value,
                                "provenance_status": "conditional_cross_server" if case in ("SO2", "BCSO2_SST") else "verified_climate2",
                            }
                        )
    write_csv(HERE / "annual_series.csv", annual_rows)
    summaries = {"chemistry": [], "radiation": []}
    for period in ("JJA", "annual"):
        metrics = CHEMISTRY if period == "annual" else {**CHEMISTRY, **RADIATION}
        weighting = "calendar-day monthly; native grid area" if period == "annual" else "equal JJA months; cos(latitude)"
        for metric, (_, unit) in metrics.items():
            group = "chemistry" if metric in CHEMISTRY else "radiation"
            for region in masks:
                for contrast, (case, control) in CONTRASTS.items():
                    x = series[(period, case, metric, region)]
                    y = series[(period, control, metric, region)]
                    result = welch_difference(x, y)
                    case_mean = float(x.mean())
                    reference_mean = float(y.mean())
                    cross_server = case in ("SO2", "BCSO2_SST") or control in ("SO2", "BCSO2_SST")
                    summaries[group].append(
                        {
                            "metric": metric,
                            "unit": unit,
                            "region": region,
                            "season": period,
                            "weighting": weighting,
                            "contrast": contrast,
                            "n_case": len(x),
                            "n_reference": len(y),
                            "case_mean": case_mean,
                            "reference_mean": reference_mean,
                            "difference": result["difference"],
                            "relative_percent": metric_relative_change(metric, case_mean, reference_mean),
                            "ci95_low": result["ci95_low"],
                            "ci95_high": result["ci95_high"],
                            "p": result["p"],
                            "method": "Welch independent two-sample t test across annual values",
                            "provenance_scope": "conditional: climate1 production executable/source-option equivalence unverified" if cross_server else "within verified climate2 set",
                        }
                    )
    write_csv(HERE / "chemistry_summary.csv", summaries["chemistry"], SUMMARY_FIELDS)
    write_csv(HERE / "radiation_summary.csv", summaries["radiation"], SUMMARY_FIELDS)
    return series, summaries


def additivity_summary(series, masks):
    coefficients = {"BCSO2": 1.0, "BC": -1.0, "SO2": -1.0, "CTRLNS": 1.0}
    rows = []
    for period in ("JJA", "annual"):
        metrics = CHEMISTRY if period == "annual" else {**CHEMISTRY, **RADIATION}
        weighting = "calendar-day monthly; native grid area" if period == "annual" else "equal JJA months; cos(latitude)"
        for metric, (_, unit) in metrics.items():
            for region in masks:
                source = {case: series[(period, case, metric, region)] for case in coefficients}
                result = linear_contrast(source, coefficients)
                rows.append(
                    {
                        "metric": metric,
                        "unit": unit,
                        "region": region,
                        "season": period,
                        "weighting": weighting,
                        "contrast": "BCSO2-BC-SO2+CTRLNS",
                        "coefficients": "BCSO2:+1;BC:-1;SO2:-1;CTRLNS:+1",
                        "n_case": 20,
                        "n_reference": 20,
                        "case_mean": "",
                        "reference_mean": "",
                        "difference": result["difference"],
                        "relative_percent": "",
                        "ci95_low": result["ci95_low"],
                        "ci95_high": result["ci95_high"],
                        "p": result["p"],
                        "method": "independent four-sample linear contrast; variance=sum(c_i^2*s_i^2/n_i); Welch-Satterthwaite df",
                        "n_by_experiment": result["n_by_experiment"],
                        "provenance_scope": "conditional: includes climate1 SO2; climate1/climate2 production source-option equivalence unverified",
                    }
                )
    write_csv(HERE / "additivity_summary.csv", rows)
    return rows


def chemistry_change_checklist(summaries):
    rows = []
    for group in ("chemistry", "radiation"):
        for row in summaries[group]:
            if (
                row["season"] == "JJA"
                and row["region"] == "ea_land"
                and row["contrast"] in ("CO2-CTRLNS", "BCSO2_SST-BCSO2")
            ):
                rows.append(
                    {
                        "contrast": row["contrast"],
                        "metric": row["metric"],
                        "unit": row["unit"],
                        "difference": row["difference"],
                        "ci95_low": row["ci95_low"],
                        "ci95_high": row["ci95_high"],
                        "p": row["p"],
                        "status": change_check_status(row["p"]),
                        "interpretation": "same emissions do not require identical chemical output; nonsignificance is not equivalence",
                        "provenance_scope": row["provenance_scope"],
                    }
                )
    write_csv(HERE / "chemistry_change_checklist.csv", rows)
    return rows


def sensitivity_summaries(series):
    windows = {
        "full_2015_2034": np.arange(20),
        "exclude_first2_2017_2034": np.arange(2, 20),
        "first_half_2015_2024": np.arange(10),
        "second_half_2025_2034": np.arange(10, 20),
    }
    rows = []
    autocorrelation = []
    for metric, (_, unit) in {**CHEMISTRY, **RADIATION}.items():
        for case in EXPERIMENTS:
            values = series[("JJA", case, metric, "ea_land")]
            r1 = float(np.corrcoef(values[:-1], values[1:])[0, 1]) if np.std(values[:-1]) and np.std(values[1:]) else None
            autocorrelation.append(
                {
                    "experiment": case,
                    "metric": metric,
                    "unit": unit,
                    "region": "ea_land",
                    "season": "JJA",
                    "n": len(values),
                    "lag1_autocorrelation": r1,
                    "note": "diagnostic only; independence is not asserted",
                }
            )
        for contrast, (case, control) in CONTRASTS.items():
            x_all = series[("JJA", case, metric, "ea_land")]
            y_all = series[("JJA", control, metric, "ea_land")]
            for window, indices in windows.items():
                result = welch_difference(x_all[indices], y_all[indices])
                rows.append(
                    {
                        "metric": metric,
                        "unit": unit,
                        "contrast": contrast,
                        "window": window,
                        "n_case": len(indices),
                        "n_reference": len(indices),
                        "difference": result["difference"],
                        "ci95_low": result["ci95_low"],
                        "ci95_high": result["ci95_high"],
                        "p": result["p"],
                        "method": "Welch independent two-sample t test; prespecified sensitivity window",
                    }
                )
    write_csv(HERE / "sensitivity_summary.csv", rows)
    write_csv(HERE / "autocorrelation_summary.csv", autocorrelation)
    return rows, autocorrelation


def legacy_reproduction(maps, legacy_jja, reference, masks):
    old_rows = list(csv.DictReader((OLD / "diagnostics/chemistry_summary.csv").open()))
    old_absorption = np.load(OLD / "absorption_jja.npz", allow_pickle=False)
    weights = reference["area"]
    rows = []
    max_abs = 0.0
    absorption_map_error = 0.0
    for case in ("CTRLNS", "BCSO2", "CO2"):
        for metric in ("aaod", "atmabs"):
            error = float(np.max(np.abs(maps["JJA"][case][metric] - old_absorption[f"{case}_{metric}"])))
            absorption_map_error = max(absorption_map_error, error)
    old_absorption.close()
    for old in old_rows:
        case = old["case"]
        metric = old["metric"]
        period = old["period"]
        region = old["region"]
        if metric in CHEMISTRY:
            current_fields = legacy_jja[case][metric] if period == "JJA" else maps["annual"][case][metric]
            control_fields = legacy_jja["CTRLNS"][metric] if period == "JJA" else maps["annual"]["CTRLNS"][metric]
        else:
            current_fields = maps["JJA"][case][metric]
            control_fields = maps["JJA"]["CTRLNS"][metric]
        current = np.array([area_mean(field, weights, masks[region]) for field in current_fields])
        control = np.array([area_mean(field, weights, masks[region]) for field in control_fields])
        values = {
            "control_mean": float(control.mean()),
            "case_mean": float(current.mean()),
            "difference": float(current.mean() - control.mean()),
        }
        for key, value in values.items():
            error = abs(value - float(old[key]))
            max_abs = max(max_abs, error)
            rows.append(
                {
                    "metric": metric,
                    "period": period,
                    "region": region,
                    "case": case,
                    "field": key,
                    "old_value": old[key],
                    "current_value": value,
                    "abs_error": error,
                    "status": "PASS" if error <= 5e-6 else "FAIL",
                }
            )
    write_csv(HERE / "legacy_reproduction.csv", rows)
    return {"summary_max_abs_error": max_abs, "absorption_map_max_abs_error": absorption_map_error, "all_pass": all(row["status"] == "PASS" for row in rows)}


def map_difference(case, control):
    result = stats.ttest_ind(case, control, axis=0, equal_var=False)
    return case.mean(axis=0) - control.mean(axis=0), np.nan_to_num(result.pvalue, nan=1.0)


def _nice_limit(fields):
    values = np.concatenate([np.abs(field[np.isfinite(field)]).ravel() for field in fields])
    q = float(np.quantile(values, 0.99))
    if q == 0:
        return 1.0
    ticks = MaxNLocator(nbins=8, symmetric=True).tick_values(-q, q)
    return float(max(abs(ticks[0]), abs(ticks[-1])))


def build_map_figure(maps, metrics, filename):
    try:
        import cartopy.crs as ccrs
    except ImportError:
        ccrs = None
    projection = ccrs.PlateCarree() if ccrs else None
    subplot_kw = {"projection": projection} if projection else {}
    figure, axes = plt.subplots(len(metrics), 3, figsize=(11.2, 2.25 * len(metrics)), subplot_kw=subplot_kw, squeeze=False)
    lat, lon = maps["lat"], maps["lon"]
    lon2, lat2 = np.meshgrid(lon, lat)
    for row, (metric, label, unit) in enumerate(metrics):
        differences = [map_difference(maps["data"][case][metric], maps["data"]["CTRLNS"][metric]) for case in SPECIES_CASES]
        limit = _nice_limit([item[0] for item in differences])
        levels = np.linspace(-limit, limit, 17)
        image = None
        for column, (case, (difference, pvalue)) in enumerate(zip(SPECIES_CASES, differences)):
            axis = axes[row, column]
            kwargs = {"transform": projection} if projection else {}
            image = axis.contourf(lon, lat, difference, levels=levels, cmap="RdBu_r", extend="both", **kwargs)
            significant = (pvalue < 0.05) & np.isfinite(difference)
            axis.scatter(lon2[significant], lat2[significant], s=0.45, color="black", alpha=0.32, linewidths=0, rasterized=True, **kwargs)
            if projection:
                axis.coastlines(linewidth=0.45)
                axis.set_extent([60, 168, 10, 63], crs=projection)
            else:
                axis.set_xlim(60, 168)
                axis.set_ylim(10, 63)
            axis.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20], color="black", linewidth=0.7, **kwargs)
            if row == 0:
                axis.set_title(f"Δ({PAPER[case]})", fontsize=10.5, fontweight="bold")
            if column == 0:
                axis.text(
                    -0.08,
                    0.5,
                    label,
                    rotation=90,
                    va="center",
                    ha="center",
                    transform=axis.transAxes,
                    fontsize=9.5,
                    fontweight="bold",
                )
            axis.tick_params(labelsize=7)
        colorbar = figure.colorbar(image, ax=axes[row, :].tolist(), orientation="vertical", fraction=0.018, pad=0.012)
        colorbar.set_label(unit, fontsize=8)
        colorbar.ax.tick_params(labelsize=7)
    figure.suptitle("JJA mean differences; dots: unadjusted grid-cell Welch p < 0.05", fontsize=11)
    figure.subplots_adjust(left=0.08, right=0.90, top=0.95, bottom=0.04, hspace=0.24, wspace=0.06)
    output = HERE / filename
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def build_forest_figure(series):
    metrics = list(CHEMISTRY.items()) + [(key, RADIATION[key]) for key in ("aaod", "irf_toa", "irf_sfc", "atmabs")]
    colors = {"BC": "#9B4A00", "SO2": "#3973AC", "BCSO2": "#111111"}
    figure, axes = plt.subplots(len(metrics), 1, figsize=(8.2, 1.18 * len(metrics)), squeeze=False)
    for row, (metric, (label, unit)) in enumerate(metrics):
        axis = axes[row, 0]
        axis.axvline(0, color="#7A8492", linewidth=0.8)
        for y, case in enumerate(SPECIES_CASES):
            result = welch_difference(series[("JJA", case, metric, "ea_land")], series[("JJA", "CTRLNS", metric, "ea_land")])
            axis.errorbar(
                result["difference"],
                y,
                xerr=[[result["difference"] - result["ci95_low"]], [result["ci95_high"] - result["difference"]]],
                fmt="o",
                color=colors[case],
                capsize=2.5,
                markersize=4,
            )
        axis.set_yticks(range(3), [PAPER[case] for case in SPECIES_CASES], fontsize=8)
        axis.set_xlabel(unit, fontsize=8)
        axis.set_title(label, loc="left", fontsize=9.5, fontweight="bold")
        axis.tick_params(axis="x", labelsize=7)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    figure.suptitle("EA-land JJA differences from CTL; independent-year Welch 95% CI", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    output = HERE / "forest_species_jja.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def figures(maps, reference, series):
    chemistry_metrics = [(key, value[0], value[1]) for key, value in CHEMISTRY.items()]
    radiation_metrics = [(key, RADIATION[key][0], RADIATION[key][1]) for key in ("aaod", "irf_toa", "irf_sfc", "atmabs")]
    wrapped = {"lat": reference["lat"], "lon": reference["lon"], "data": maps["JJA"]}
    paths = [
        build_map_figure(wrapped, chemistry_metrics, "maps_chemistry_jja.png"),
        build_map_figure(wrapped, radiation_metrics, "maps_absorption_irf_jja.png"),
        build_forest_figure(series),
    ]
    return {path.name: sha256(path) for path in paths}


def traceability(maps, legacy_jja, reference, masks, series, summaries, absorption_manifest, chem_entries):
    case, year, metric = "BC", 2015, "aod550_bc"
    with np.load(chem_entries[(case, year)]["path"], allow_pickle=False) as cache:
        point_months = [float(cache[metric][month - 1, 26, 62]) for month in JJA]
        cache_id = json.loads(str(cache["metadata_json"]))["cache_id"]
    derived_point = float(maps["JJA"][case][metric][0, 26, 62])
    expected_point = float(np.mean(point_months))
    summary_row = next(
        row
        for row in summaries["chemistry"]
        if row["metric"] == metric and row["region"] == "ea_land" and row["season"] == "JJA" and row["contrast"] == "BC-CTRLNS"
    )
    radiation_samples = [
        row for row in absorption_manifest["raw_samples"] if row["experiment"] == case and row["year"] == year
    ]
    radiation_expected = float(np.mean([row["aaod"] for row in radiation_samples]))
    radiation_actual = float(maps["JJA"][case]["aaod"][0, 26, 62])
    output = {
        "chemistry": {
            "source_cache": chem_entries[(case, year)]["path"],
            "cache_id": cache_id,
            "metric": metric,
            "months": list(JJA),
            "raw_cache_point_values": point_months,
            "expected_equal_month_jja_point": expected_point,
            "derived_jja_point": derived_point,
            "point_abs_error": abs(expected_point - derived_point),
            "annual_series_ea_land": float(series[("JJA", case, metric, "ea_land")][0]),
            "summary_difference": summary_row["difference"],
        },
        "radiation": {
            "source_bpch_samples": radiation_samples,
            "metric": "aaod",
            "expected_equal_month_jja_point": radiation_expected,
            "derived_jja_point": radiation_actual,
            "point_abs_error": abs(radiation_expected - radiation_actual),
            "annual_series_ea_land": float(series[("JJA", case, "aaod", "ea_land")][0]),
        },
    }
    (HERE / "traceability_checks.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    return output


def write_csv(path, rows, fieldnames=None):
    if not rows:
        raise ValueError(f"no rows for {path}")
    fields = list(fieldnames or rows[0].keys())
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_outputs():
    registry = load_registry()
    chem_document, chem_entries = load_cache_entries("cache_index.json", "AVAILABLE")
    grims_document, grims_entries = load_cache_entries("grims_cache_index.json")
    if chem_document["method_version"] != "chem-monthly-cache-v1":
        raise RuntimeError("chemistry cache method version changed")
    for case in EXPERIMENTS:
        if any(chem_entries[(case, year)]["run_id"] != registry[case]["run_id"] for year in YEARS):
            raise RuntimeError(f"chemistry cache run_id mismatch: {case}")
    absorption_path, absorption_manifest = validate_absorption_cache(registry)
    maps, legacy_jja, reference, masks = load_maps(chem_entries, grims_entries, absorption_path)
    series, summaries = series_and_summaries(maps, reference, masks, registry)
    additivity = additivity_summary(series, masks)
    checklist = chemistry_change_checklist(summaries)
    sensitivity, autocorrelation = sensitivity_summaries(series)
    reproduction = legacy_reproduction(maps, legacy_jja, reference, masks)
    figure_hashes = figures(maps, reference, series)
    trace = traceability(maps, legacy_jja, reference, masks, series, summaries, absorption_manifest, chem_entries)
    validation = {
        "method_version": "session2-chem-radiation-v1",
        "code_sha256": sha256(__file__),
        "cache_contract": {
            "chemistry_method": chem_document["method_version"],
            "chemistry_entries": len(chem_entries),
            "grims_method": grims_document["method_version"],
            "grims_entries": len(grims_entries),
            "absorption_method": absorption_manifest["method_version"],
            "absorption_cache_sha256": absorption_manifest["cache_sha256"],
        },
        "counts": {
            "annual_series": sum(1 for _ in csv.DictReader((HERE / "annual_series.csv").open())),
            "chemistry_summary": len(summaries["chemistry"]),
            "radiation_summary": len(summaries["radiation"]),
            "additivity_summary": len(additivity),
            "chemistry_change_checklist": len(checklist),
            "sensitivity_summary": len(sensitivity),
            "autocorrelation_summary": len(autocorrelation),
        },
        "mask_cells": {key: int(value.sum()) for key, value in masks.items()},
        "legacy_reproduction": reproduction,
        "traceability": {
            "chemistry_point_abs_error": trace["chemistry"]["point_abs_error"],
            "radiation_point_abs_error": trace["radiation"]["point_abs_error"],
        },
        "figures": figure_hashes,
        "map_grid_tests": "Welch p<0.05 without multiple-testing correction; exploratory stippling only",
        "provenance_limit": "SO2 and BCSO2_SST climate1 production executable hash and climate1/climate2 source-option equivalence remain unverified",
        "status": "PASS" if reproduction["all_pass"] and max(trace["chemistry"]["point_abs_error"], trace["radiation"]["point_abs_error"]) < 2e-7 else "FAIL",
    }
    (HERE / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "outputs", "all"), nargs="?", default="all")
    args = parser.parse_args()
    registry = load_registry()
    if args.stage in ("extract", "all"):
        validate_absorption_cache(registry)
    if args.stage in ("outputs", "all"):
        run_outputs()


if __name__ == "__main__":
    main()

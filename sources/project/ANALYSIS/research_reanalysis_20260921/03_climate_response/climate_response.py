#!/usr/bin/env python3
"""Session 3 near-surface climate-response analysis for six GRIMs runs."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import stats


HERE = Path(__file__).resolve().parent
QC = HERE.parent / "01_data_qc"
YEARS = tuple(range(2015, 2035))
JJA = (6, 7, 8)
EXPERIMENTS = ("CTRLNS", "BCSO2", "CO2", "BC", "SO2", "BCSO2_SST")
PAPER = {
    "CTRLNS": "CTL",
    "BCSO2": "BC+SO2",
    "CO2": "CO2",
    "BC": "BC",
    "SO2": "SO2",
    "BCSO2_SST": "BC+SO2+SST",
}
METRICS = {
    "tas": ("T2m", "K"),
    "huss": ("q2m", "g kg-1"),
    "rh": ("RH2m", "percentage point"),
    "swnet": ("surface net SW", "W m-2"),
    "lwnet": ("surface net LW", "W m-2"),
    "hfss": ("sensible heat flux", "W m-2"),
    "hfls": ("latent heat flux", "W m-2"),
}
RESPONSES = {
    "BCSO2-CTRLNS": ("BCSO2", "CTRLNS"),
    "CO2-CTRLNS": ("CO2", "CTRLNS"),
    "BC-CTRLNS": ("BC", "CTRLNS"),
    "SO2-CTRLNS": ("SO2", "CTRLNS"),
    "BCSO2_SST-CTRLNS": ("BCSO2_SST", "CTRLNS"),
}
DIRECT = {
    "BCSO2-CO2": ("BCSO2", "CO2"),
    "BCSO2_SST-BCSO2": ("BCSO2_SST", "BCSO2"),
}
WINDOWS = {
    "full_2015_2034": np.arange(20),
    "exclude_first1_2016_2034": np.arange(1, 20),
    "exclude_first5_2020_2034": np.arange(5, 20),
    "first_half_2015_2024": np.arange(10),
    "second_half_2025_2034": np.arange(10, 20),
}
SUMMARY_FIELDS = (
    "metric", "unit", "region", "season", "weighting", "contrast", "n_case", "n_reference",
    "case_mean", "reference_mean", "difference", "ci95_low", "ci95_high", "p", "method",
    "provenance_scope",
)


def qsat_bolton(temperature_k, pressure_pa):
    """Saturation specific humidity over water from Bolton vapor pressure."""
    temperature_k = np.asarray(temperature_k, float)
    pressure_pa = np.asarray(pressure_pa, float)
    temperature_c = temperature_k - 273.15
    vapor_pressure_hpa = 6.112 * np.exp(17.67 * temperature_c / (temperature_c + 243.5))
    pressure_hpa = pressure_pa / 100.0
    denominator = pressure_hpa - 0.378 * vapor_pressure_hpa
    if np.any(~np.isfinite(denominator)) or np.any(denominator <= 0):
        raise ValueError("invalid temperature or pressure for saturation specific humidity")
    return 0.622 * vapor_pressure_hpa / denominator


def relative_humidity(specific_humidity, temperature_k, pressure_pa):
    """Fractional RH diagnosed without clipping from matching 2 m T/q and surface pressure."""
    specific_humidity = np.asarray(specific_humidity, float)
    result = specific_humidity / qsat_bolton(temperature_k, pressure_pa)
    if not np.isfinite(result).all():
        raise ValueError("relative humidity contains nonfinite values")
    return result


def humidity_decomposition(case_t, case_q, case_p, reference_t, reference_q, reference_p):
    """Exact symmetric finite-difference q partition into T, pressure, RH, and residual."""
    case_t, case_q, case_p = map(lambda value: np.asarray(value, float), (case_t, case_q, case_p))
    reference_t, reference_q, reference_p = map(
        lambda value: np.asarray(value, float), (reference_t, reference_q, reference_p)
    )
    shapes = {value.shape for value in (case_t, case_q, case_p, reference_t, reference_q, reference_p)}
    if len(shapes) != 1:
        raise ValueError("humidity decomposition inputs must have identical shapes")

    qs_case = qsat_bolton(case_t, case_p)
    qs_reference = qsat_bolton(reference_t, reference_p)
    rh_case = relative_humidity(case_q, case_t, case_p)
    rh_reference = relative_humidity(reference_q, reference_t, reference_p)

    qs_case_t_reference_p = qsat_bolton(case_t, reference_p)
    qs_reference_t_case_p = qsat_bolton(reference_t, case_p)
    delta_qs_temperature = 0.5 * (
        (qs_case - qs_reference_t_case_p) + (qs_case_t_reference_p - qs_reference)
    )
    delta_qs_pressure = 0.5 * (
        (qs_case - qs_case_t_reference_p) + (qs_reference_t_case_p - qs_reference)
    )
    mean_rh = 0.5 * (rh_case + rh_reference)
    mean_qs = 0.5 * (qs_case + qs_reference)
    temperature = mean_rh * delta_qs_temperature
    pressure = mean_rh * delta_qs_pressure
    rh = mean_qs * (rh_case - rh_reference)
    residual = case_q - reference_q - temperature - pressure - rh
    return {
        "temperature": temperature,
        "pressure": pressure,
        "relative_humidity": rh,
        "residual": residual,
    }


def derived_monthly_fields(raw):
    """Return climate fields in reporting units with documented flux signs."""
    required = ("tas", "huss", "sp", "rsds", "rsus", "rlds", "rlus", "hfss", "hfls")
    fields = {key: np.asarray(raw[key], float) for key in required}
    if len({value.shape for value in fields.values()}) != 1:
        raise ValueError("monthly climate fields must have identical shapes")
    if not all(np.isfinite(value).all() for value in fields.values()):
        raise ValueError("monthly climate fields contain nonfinite values")
    return {
        "tas": fields["tas"],
        "huss": fields["huss"] * 1000.0,
        "rh": relative_humidity(fields["huss"], fields["tas"], fields["sp"]) * 100.0,
        "swnet": fields["rsds"] - fields["rsus"],
        "lwnet": fields["rlds"] - fields["rlus"],
        "hfss": fields["hfss"],
        "hfls": fields["hfls"],
    }


def area_mean(field, weights, mask):
    field = np.asarray(field, float)
    weights = np.asarray(weights, float)
    mask = np.asarray(mask, bool)
    if field.shape != weights.shape or field.shape != mask.shape or not mask.any():
        raise ValueError("field, weights, and nonempty mask must have identical shapes")
    selected = mask & np.isfinite(field) & np.isfinite(weights)
    if selected.sum() != mask.sum() or np.any(weights[selected] <= 0):
        raise ValueError("selected field or weights are invalid")
    return float(np.sum(field[selected] * weights[selected]) / np.sum(weights[selected]))


def load_climate_data():
    """Load only the validated session-1 caches named by their indexes."""
    registry_data = json.loads((QC / "source_registry.json").read_text())
    registry = {row["internal_experiment"]: row for row in registry_data["records"]}
    index = json.loads((QC / "grims_cache_index.json").read_text())
    if index.get("method_version") != "session1-grims-monthly-v1" or len(index.get("entries", [])) != 120:
        raise RuntimeError("unexpected GRIMs cache index")
    entries = {(row["experiment"], row["year"]): row for row in index["entries"]}
    if set(entries) != {(case, year) for case in EXPERIMENTS for year in YEARS}:
        raise RuntimeError("GRIMs cache index does not cover the six experiments and 20 years")

    chemistry_index = json.loads((QC / "cache_index.json").read_text())
    if chemistry_index.get("method_version") != "chem-monthly-cache-v1":
        raise RuntimeError("unexpected chemistry cache index")
    reduction_source = Path(chemistry_index["entries"][0]["path"])
    with np.load(reduction_source, allow_pickle=False) as cache:
        reduction = cache["east_asia_reduction_mask"].astype(bool)

    maps = {case: {} for case in EXPERIMENTS}
    maps["_monthly"] = {case: {key: [] for key in ("tas", "huss", "sp", "tsk")} for case in EXPERIMENTS}
    reference = None
    required_units = {
        "tas": "K",
        "huss": "kg kg-1",
        "sp": "Pa",
        "rsds": "W m-2",
        "rsus": "W m-2",
        "rlds": "W m-2",
        "rlus": "W m-2",
        "hfss": "W m-2",
        "hfls": "W m-2",
        "tsk": "K",
    }
    for case in EXPERIMENTS:
        collected = {key: [] for key in ("tas", "huss", "rh", "swnet", "lwnet", "hfss", "hfls", "sp", "tsk")}
        for year in YEARS:
            row = entries[(case, year)]
            if row.get("status") != "CREATED":
                raise RuntimeError(f"unavailable GRIMs cache: {case} {year}")
            path = Path(row["path"])
            with np.load(path, allow_pickle=False) as cache:
                metadata = json.loads(str(cache["metadata_json"]))
                if metadata.get("method_version") != "session1-grims-monthly-v1":
                    raise RuntimeError(f"cache method mismatch: {path}")
                if metadata.get("experiment") != case or metadata.get("year") != year:
                    raise RuntimeError(f"cache identity mismatch: {path}")
                units = {key: value["units"] for key, value in metadata["variables"].items()}
                if any(units.get(key) != unit for key, unit in required_units.items()):
                    raise RuntimeError(f"cache unit mismatch: {path}")
                if reference is None:
                    reference = {
                        "lat": cache["lat"].astype(float),
                        "lon": cache["lon"].astype(float),
                        "land": cache["land"].astype(bool),
                        "reduction_source": str(reduction_source),
                    }
                np.testing.assert_array_equal(cache["lat"], reference["lat"])
                np.testing.assert_array_equal(cache["lon"], reference["lon"])
                np.testing.assert_array_equal(cache["land"], reference["land"])
                use = np.isin(cache["months"], JJA)
                if use.sum() != 3:
                    raise RuntimeError(f"JJA months missing: {path}")
                raw = {key: cache[key][use].astype(float) for key in required_units if key != "tsk"}
                derived = derived_monthly_fields(raw)
                for key, values in derived.items():
                    collected[key].append(values.mean(axis=0))
                collected["sp"].append(raw["sp"].mean(axis=0))
                collected["tsk"].append(cache["tsk"][use].astype(float).mean(axis=0))
                for key in ("tas", "huss", "sp", "tsk"):
                    maps["_monthly"][case][key].append(cache[key][use].copy())
        for key, values in collected.items():
            maps[case][key] = np.stack(values)
        for key, values in maps["_monthly"][case].items():
            maps["_monthly"][case][key] = np.stack(values)

    lon2, lat2 = np.meshgrid(reference["lon"], reference["lat"])
    ea_all = (lat2 >= 20.0) & (lat2 <= 53.0) & (lon2 >= 95.0) & (lon2 <= 133.0)
    masks = {
        "global": np.ones_like(ea_all, bool),
        "ea_all": ea_all,
        "ea_land": ea_all & reference["land"],
        "ea_ocean": ea_all & ~reference["land"],
        "reduction": reduction,
    }
    expected_counts = {"ea_all": 340, "ea_land": 274, "ea_ocean": 66, "reduction": 418}
    if any(int(masks[key].sum()) != count for key, count in expected_counts.items()):
        raise RuntimeError("analysis mask cell counts changed")
    return maps, reference, masks, registry


def welch_difference(case, reference):
    case = np.asarray(case, float)
    reference = np.asarray(reference, float)
    if case.ndim != 1 or reference.ndim != 1 or len(case) < 2 or len(reference) < 2:
        raise ValueError("Welch samples must be one-dimensional with n >= 2")
    difference = float(case.mean() - reference.mean())
    variance_case = float(case.var(ddof=1) / len(case))
    variance_reference = float(reference.var(ddof=1) / len(reference))
    variance = variance_case + variance_reference
    if variance == 0:
        return {
            "difference": difference,
            "ci95_low": difference,
            "ci95_high": difference,
            "p": 1.0 if difference == 0 else 0.0,
            "df": math.inf,
        }
    df = variance**2 / (
        variance_case**2 / (len(case) - 1) + variance_reference**2 / (len(reference) - 1)
    )
    half_width = float(stats.t.ppf(0.975, df) * math.sqrt(variance))
    p = float(2.0 * stats.t.sf(abs(difference / math.sqrt(variance)), df))
    return {
        "difference": difference,
        "ci95_low": difference - half_width,
        "ci95_high": difference + half_width,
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
    variance = float(sum(terms.values()))
    if variance == 0:
        df = math.inf
        half_width = 0.0
        p = 1.0 if difference == 0 else 0.0
    else:
        denominator = sum(terms[key] ** 2 / (len(arrays[key]) - 1) for key in coefficients)
        df = variance**2 / denominator
        half_width = float(stats.t.ppf(0.975, df) * math.sqrt(variance))
        p = float(2.0 * stats.t.sf(abs(difference / math.sqrt(variance)), df))
    return {
        "difference": difference,
        "ci95_low": difference - half_width,
        "ci95_high": difference + half_width,
        "p": p,
        "df": float(df),
        "n_by_experiment": ";".join(f"{key}:{len(arrays[key])}" for key in coefficients),
    }


def lag1_correlation(values):
    values = np.asarray(values, float)
    if values.ndim != 1 or len(values) < 3:
        raise ValueError("lag-1 correlation needs a one-dimensional series with n >= 3")
    if np.std(values[:-1]) == 0 or np.std(values[1:]) == 0:
        return math.nan
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def block_bootstrap_contrast(series, coefficients, block_length=2, repetitions=20000, seed=20260921):
    """Independent circular moving-block bootstrap for a linear contrast of means."""
    arrays = {key: np.asarray(series[key], float) for key in coefficients}
    if set(arrays) != set(coefficients) or any(value.ndim != 1 or len(value) < 2 for value in arrays.values()):
        raise ValueError("bootstrap samples must be one-dimensional with n >= 2")
    if block_length < 1 or repetitions < 1:
        raise ValueError("block_length and repetitions must be positive")
    rng = np.random.default_rng(seed)
    draws = np.zeros(repetitions, float)
    for key, values in arrays.items():
        blocks = math.ceil(len(values) / block_length)
        starts = rng.integers(0, len(values), size=(repetitions, blocks))
        offsets = np.arange(block_length)
        indices = (starts[..., None] + offsets) % len(values)
        sampled = values[indices.reshape(repetitions, -1)[:, : len(values)]]
        draws += coefficients[key] * sampled.mean(axis=1)
    difference = float(sum(coefficients[key] * arrays[key].mean() for key in coefficients))
    tail_low = (np.count_nonzero(draws <= 0.0) + 1) / (repetitions + 1)
    tail_high = (np.count_nonzero(draws >= 0.0) + 1) / (repetitions + 1)
    return {
        "difference": difference,
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "p": float(min(1.0, 2.0 * min(tail_low, tail_high))),
        "block_length": block_length,
        "repetitions": repetitions,
        "seed": seed,
        "resampling_rule": "independent circular blocks by experiment",
    }


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = tuple(rows[0]) if rows else ()
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def provenance_scope(case, reference):
    if case in ("SO2", "BCSO2_SST") or reference in ("SO2", "BCSO2_SST"):
        return "conditional: climate1 production executable and climate1/climate2 source-option equivalence unverified"
    return "within verified climate2 set"


def make_summary_row(metric, region, contrast, case, reference, case_values, reference_values):
    result = welch_difference(case_values, reference_values)
    return {
        "metric": metric,
        "unit": METRICS[metric][1],
        "region": region,
        "season": "JJA",
        "weighting": "equal JJA months; cos(latitude)",
        "contrast": contrast,
        "n_case": len(case_values),
        "n_reference": len(reference_values),
        "case_mean": float(np.mean(case_values)),
        "reference_mean": float(np.mean(reference_values)),
        "difference": result["difference"],
        "ci95_low": result["ci95_low"],
        "ci95_high": result["ci95_high"],
        "p": result["p"],
        "method": "Welch independent two-sample t test across annual values",
        "provenance_scope": provenance_scope(case, reference),
    }


def build_series_and_main_tables(maps, reference, masks, registry):
    weights = np.broadcast_to(np.cos(np.deg2rad(reference["lat"]))[:, None], (94, 192))
    regions = ("global", "ea_all", "ea_land", "ea_ocean", "reduction")
    series = {}
    annual_rows = []
    for case in EXPERIMENTS:
        for metric, (_, unit) in METRICS.items():
            for region in regions:
                values = np.array([area_mean(field, weights, masks[region]) for field in maps[case][metric]])
                series[(case, metric, region)] = values
                for year, value in zip(YEARS, values):
                    annual_rows.append({
                        "experiment": case,
                        "paper_experiment": PAPER[case],
                        "run_id": registry[case]["run_id"],
                        "origin_server": registry[case]["origin_server"],
                        "year": year,
                        "metric": metric,
                        "unit": unit,
                        "region": region,
                        "season": "JJA",
                        "weighting": "equal JJA months; cos(latitude)",
                        "value": value,
                        "provenance_status": "conditional_cross_server" if case in ("SO2", "BCSO2_SST") else "verified_climate2",
                    })
    write_csv(HERE / "annual_series.csv", annual_rows)

    response_rows = []
    direct_rows = []
    for target, contrasts in ((response_rows, RESPONSES), (direct_rows, DIRECT)):
        for contrast, (case, control) in contrasts.items():
            for metric in METRICS:
                for region in regions:
                    target.append(make_summary_row(
                        metric, region, contrast, case, control,
                        series[(case, metric, region)], series[(control, metric, region)],
                    ))
    write_csv(HERE / "response_summary.csv", response_rows, SUMMARY_FIELDS)
    write_csv(HERE / "direct_contrasts.csv", direct_rows, SUMMARY_FIELDS)
    return series, response_rows, direct_rows


def build_additivity(series):
    coefficients = {"BCSO2": 1.0, "BC": -1.0, "SO2": -1.0, "CTRLNS": 1.0}
    rows = []
    for metric, (_, unit) in METRICS.items():
        for region in ("global", "ea_all", "ea_land", "ea_ocean", "reduction"):
            inputs = {case: series[(case, metric, region)] for case in coefficients}
            result = linear_contrast(inputs, coefficients)
            rows.append({
                "metric": metric,
                "unit": unit,
                "region": region,
                "season": "JJA",
                "weighting": "equal JJA months; cos(latitude)",
                "contrast": "BCSO2-BC-SO2+CTRLNS",
                "coefficients": "BCSO2:+1;BC:-1;SO2:-1;CTRLNS:+1",
                "n_case": 20,
                "n_reference": 20,
                "case_mean": "",
                "reference_mean": "",
                "difference": result["difference"],
                "ci95_low": result["ci95_low"],
                "ci95_high": result["ci95_high"],
                "p": result["p"],
                "method": "independent four-sample linear contrast; Welch-Satterthwaite df",
                "n_by_experiment": result["n_by_experiment"],
                "provenance_scope": "conditional: includes climate1 SO2; climate1/climate2 source-option equivalence unverified",
            })
    write_csv(HERE / "additivity_summary.csv", rows)
    return rows


def build_robustness(series):
    contrasts = {**RESPONSES, **DIRECT}
    sensitivity_rows = []
    autocorrelation_rows = []
    robustness_rows = []
    for case in EXPERIMENTS:
        for metric in METRICS:
            values = series[(case, metric, "ea_land")]
            autocorrelation_rows.append({
                "series_type": "experiment",
                "series": case,
                "metric": metric,
                "n": len(values),
                "lag1_autocorrelation": lag1_correlation(values),
                "note": "raw experiment series; diagnostic only",
            })
    for contrast, (case, control) in contrasts.items():
        for metric, (_, unit) in METRICS.items():
            x = series[(case, metric, "ea_land")]
            y = series[(control, metric, "ea_land")]
            paired_diagnostic = x - y
            contrast_r1 = lag1_correlation(paired_diagnostic)
            autocorrelation_rows.append({
                "series_type": "calendar-year difference diagnostic",
                "series": contrast,
                "metric": metric,
                "n": len(paired_diagnostic),
                "lag1_autocorrelation": contrast_r1,
                "note": "used only to diagnose persistence; inference remains independent-sample Welch/bootstrap",
            })
            window_results = []
            for window, indices in WINDOWS.items():
                result = welch_difference(x[indices], y[indices])
                row = {
                    "metric": metric,
                    "unit": unit,
                    "region": "ea_land",
                    "season": "JJA",
                    "weighting": "equal JJA months; cos(latitude)",
                    "contrast": contrast,
                    "window": window,
                    "start_year": YEARS[int(indices[0])],
                    "end_year": YEARS[int(indices[-1])],
                    "n_case": len(indices),
                    "n_reference": len(indices),
                    "case_mean": float(x[indices].mean()),
                    "reference_mean": float(y[indices].mean()),
                    "difference": result["difference"],
                    "ci95_low": result["ci95_low"],
                    "ci95_high": result["ci95_high"],
                    "p": result["p"],
                    "method": "Welch independent two-sample t test; prespecified period sensitivity",
                    "provenance_scope": provenance_scope(case, control),
                }
                sensitivity_rows.append(row)
                window_results.append(row)
            full = window_results[0]
            bootstrap = block_bootstrap_contrast(
                {case: x, control: y}, {case: 1.0, control: -1.0},
                block_length=2, repetitions=20000, seed=20260921,
            )
            raw_r1 = [lag1_correlation(x), lag1_correlation(y)]
            finite_raw_r1 = [abs(value) for value in raw_r1 if np.isfinite(value)]
            signs = [int(np.sign(row["difference"])) for row in window_results]
            robustness_rows.append({
                "metric": metric,
                "unit": unit,
                "region": "ea_land",
                "contrast": contrast,
                "difference": full["difference"],
                "welch_ci95_low": full["ci95_low"],
                "welch_ci95_high": full["ci95_high"],
                "welch_p": full["p"],
                "block_ci95_low": bootstrap["ci95_low"],
                "block_ci95_high": bootstrap["ci95_high"],
                "block_p": bootstrap["p"],
                "block_length": bootstrap["block_length"],
                "bootstrap_repetitions": bootstrap["repetitions"],
                "bootstrap_seed": bootstrap["seed"],
                "resampling_rule": bootstrap["resampling_rule"],
                "max_abs_raw_lag1": max(finite_raw_r1) if finite_raw_r1 else math.nan,
                "calendar_year_difference_lag1": contrast_r1,
                "same_sign_all_prespecified_windows": len(set(signs)) == 1,
                "welch_p_lt_005_windows": sum(row["p"] < 0.05 for row in window_results),
                "windows_total": len(window_results),
                "provenance_scope": provenance_scope(case, control),
                "interpretation_limit": "20 years and block length 2 give a sensitivity estimate, not asymptotic proof",
            })
    write_csv(HERE / "sensitivity_summary.csv", sensitivity_rows)
    write_csv(HERE / "autocorrelation_summary.csv", autocorrelation_rows)
    write_csv(HERE / "robustness_summary.csv", robustness_rows)
    return sensitivity_rows, autocorrelation_rows, robustness_rows


def build_time_diagnostics(series):
    rows = []
    years = np.asarray(YEARS, float)
    definitions = {**{case: (case, None) for case in EXPERIMENTS}, **{name: pair for name, pair in {**RESPONSES, **DIRECT}.items()}}
    for name, (case, control) in definitions.items():
        for metric in METRICS:
            values = series[(case, metric, "ea_land")].copy()
            series_type = "experiment"
            if control is not None:
                values -= series[(control, metric, "ea_land")]
                series_type = "calendar-year difference diagnostic"
            fit = stats.linregress(years, values)
            std = values.std(ddof=1)
            z = np.abs((values - values.mean()) / std) if std > 0 else np.zeros_like(values)
            index = int(np.argmax(z))
            rows.append({
                "series_type": series_type,
                "series": name,
                "metric": metric,
                "n": len(values),
                "linear_slope_per_year": float(fit.slope),
                "slope_p": float(fit.pvalue),
                "lag1_autocorrelation": lag1_correlation(values),
                "max_abs_standardized_anomaly": float(z[index]),
                "largest_anomaly_year": YEARS[index],
                "note": "exploratory drift/outlier diagnostic; no period was selected from this result",
            })
    write_csv(HERE / "time_diagnostics.csv", rows)
    return rows


def build_humidity_decomposition(maps, reference, masks):
    weights = np.broadcast_to(np.cos(np.deg2rad(reference["lat"]))[:, None], (94, 192))
    contrasts = {**RESPONSES, **DIRECT}
    annual_rows = []
    summary_rows = []
    maximum_closure = 0.0
    for contrast, (case, control) in contrasts.items():
        monthly = maps["_monthly"]
        result = humidity_decomposition(
            monthly[case]["tas"], monthly[case]["huss"], monthly[case]["sp"],
            monthly[control]["tas"], monthly[control]["huss"], monthly[control]["sp"],
        )
        total = np.asarray(monthly[case]["huss"], float) - np.asarray(monthly[control]["huss"], float)
        components = {"total": total, **result}
        closure = total - sum(result.values())
        maximum_closure = max(maximum_closure, float(np.max(np.abs(closure))))
        for component, values in components.items():
            annual_maps = values.mean(axis=1) * 1000.0
            annual = np.array([area_mean(field, weights, masks["ea_land"]) for field in annual_maps])
            for year, value in zip(YEARS, annual):
                annual_rows.append({
                    "contrast": contrast,
                    "year": year,
                    "component": component,
                    "unit": "g kg-1",
                    "region": "ea_land",
                    "value": value,
                    "method": "calendar-year matched monthly-grid symmetric finite difference; diagnostic only",
                })
            summary_rows.append({
                "contrast": contrast,
                "component": component,
                "unit": "g kg-1",
                "region": "ea_land",
                "mean": float(annual.mean()),
                "interannual_sd": float(annual.std(ddof=1)),
                "minimum": float(annual.min()),
                "maximum": float(annual.max()),
                "method": "monthly-grid symmetric finite difference: exact T, pressure, RH product partition; no paired significance test",
                "provenance_scope": provenance_scope(case, control),
            })
    write_csv(HERE / "humidity_decomposition_annual.csv", annual_rows)
    write_csv(HERE / "humidity_decomposition.csv", summary_rows)
    return summary_rows, maximum_closure


def build_sst_pathway(maps, reference, masks, series):
    weights = np.broadcast_to(np.cos(np.deg2rad(reference["lat"]))[:, None], (94, 192))
    rows = []
    specifications = [
        ("tsk", "K", "ea_ocean", maps["BCSO2_SST"]["tsk"], maps["BCSO2"]["tsk"]),
        ("tas", "K", "ea_land", maps["BCSO2_SST"]["tas"], maps["BCSO2"]["tas"]),
        ("huss", "g kg-1", "ea_land", maps["BCSO2_SST"]["huss"], maps["BCSO2"]["huss"]),
        ("rh", "percentage point", "ea_land", maps["BCSO2_SST"]["rh"], maps["BCSO2"]["rh"]),
        ("hfls", "W m-2", "ea_land", maps["BCSO2_SST"]["hfls"], maps["BCSO2"]["hfls"]),
    ]
    for metric, unit, region, case_maps, control_maps in specifications:
        case_values = np.array([area_mean(field, weights, masks[region]) for field in case_maps])
        control_values = np.array([area_mean(field, weights, masks[region]) for field in control_maps])
        welch = welch_difference(case_values, control_values)
        bootstrap = block_bootstrap_contrast(
            {"BCSO2_SST": case_values, "BCSO2": control_values},
            {"BCSO2_SST": 1.0, "BCSO2": -1.0}, block_length=2, repetitions=20000, seed=20260921,
        )
        rows.append({
            "metric": metric,
            "unit": unit,
            "region": region,
            "contrast": "BCSO2_SST-BCSO2",
            "n_case": 20,
            "n_reference": 20,
            "case_mean": float(case_values.mean()),
            "reference_mean": float(control_values.mean()),
            "difference": welch["difference"],
            "welch_ci95_low": welch["ci95_low"],
            "welch_ci95_high": welch["ci95_high"],
            "welch_p": welch["p"],
            "block_ci95_low": bootstrap["ci95_low"],
            "block_ci95_high": bootstrap["ci95_high"],
            "block_p": bootstrap["p"],
            "method": "Welch plus independent circular block bootstrap; equal JJA months; cos(latitude)",
            "provenance_scope": provenance_scope("BCSO2_SST", "BCSO2"),
        })
    write_csv(HERE / "sst_pathway.csv", rows)
    return rows


def build_spatial_associations(maps, masks):
    absorption_path = HERE.parent / "02_chem_radiation" / "absorption_radiation_jja.npz"
    rows = []
    with np.load(absorption_path, allow_pickle=False) as absorption:
        np.testing.assert_array_equal(absorption["years"], YEARS)
        for case in ("BC", "SO2", "BCSO2"):
            driver_maps = {
                "atmabs": absorption[f"{case}_atmabs"].mean(axis=0) - absorption["CTRLNS_atmabs"].mean(axis=0),
                "irf_sfc": absorption[f"{case}_irf_sfc"].mean(axis=0) - absorption["CTRLNS_irf_sfc"].mean(axis=0),
                "swnet": maps[case]["swnet"].mean(axis=0) - maps["CTRLNS"]["swnet"].mean(axis=0),
                "lwnet": maps[case]["lwnet"].mean(axis=0) - maps["CTRLNS"]["lwnet"].mean(axis=0),
            }
            for driver, driver_map in driver_maps.items():
                for response in ("tas", "huss", "rh", "hfss", "hfls"):
                    response_map = maps[case][response].mean(axis=0) - maps["CTRLNS"][response].mean(axis=0)
                    x = driver_map[masks["ea_land"]]
                    y = response_map[masks["ea_land"]]
                    rows.append({
                        "experiment": case,
                        "driver_metric": driver,
                        "response_metric": response,
                        "region": "ea_land",
                        "n_grid_cells": len(x),
                        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
                        "method": "descriptive correlation of 20-year mean response maps",
                        "inference": "no p-value; grid cells are spatially dependent and comparisons are multiple",
                        "provenance_scope": provenance_scope(case, "CTRLNS"),
                    })
    write_csv(HERE / "spatial_associations.csv", rows)
    return rows


def map_difference(case, control):
    test = stats.ttest_ind(case, control, axis=0, equal_var=False)
    return case.mean(axis=0) - control.mean(axis=0), np.nan_to_num(test.pvalue, nan=1.0)


def _map_limit(fields, domain_mask):
    values = np.concatenate([np.abs(field[domain_mask]) for field in fields])
    value = float(np.quantile(values[np.isfinite(values)], 0.99))
    return value if value > 0 else 1.0


def build_map_forest_figure(maps, reference, masks, rows, contrasts, metrics, filename, title):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-session3-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import cartopy.crs as ccrs
    except ImportError:
        ccrs = None
    projection = ccrs.PlateCarree() if ccrs else None
    subplot_kw = {"projection": projection} if projection else {}
    columns = len(contrasts)
    figure = plt.figure(figsize=(3.0 * columns + 3.6, 2.35 * len(metrics) + 0.5))
    grid = figure.add_gridspec(
        len(metrics), columns + 3, width_ratios=[1] * columns + [0.055, 0.24, 0.78], hspace=0.28, wspace=0.12
    )
    lon2, lat2 = np.meshgrid(reference["lon"], reference["lat"])
    domain = (lat2 >= 10) & (lat2 <= 63) & (lon2 >= 60) & (lon2 <= 168)
    colors = ["#25364A", "#A34A28", "#3572A5"]
    row_lookup = {(row["contrast"], row["metric"], row["region"]): row for row in rows}
    layout_pairs = []
    for row_index, metric in enumerate(metrics):
        differences = [map_difference(maps[case][metric], maps[control][metric]) for _, case, control in contrasts]
        limit = _map_limit([item[0] for item in differences], domain)
        levels = np.linspace(-limit, limit, 17)
        image = None
        for column, ((label, case, control), (difference, pvalue)) in enumerate(zip(contrasts, differences)):
            axis = figure.add_subplot(grid[row_index, column], projection=projection) if projection else figure.add_subplot(grid[row_index, column])
            kwargs = {"transform": projection} if projection else {}
            image = axis.contourf(reference["lon"], reference["lat"], difference, levels=levels, cmap="RdBu_r", extend="both", **kwargs)
            significant = (pvalue < 0.05) & domain
            axis.scatter(lon2[significant], lat2[significant], s=0.45, color="black", alpha=0.28, linewidths=0, rasterized=True, **kwargs)
            if projection:
                axis.coastlines(linewidth=0.45)
                axis.set_extent([60, 168, 10, 63], crs=projection)
            else:
                axis.set_xlim(60, 168)
                axis.set_ylim(10, 63)
            axis.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20], color="black", linewidth=0.7, **kwargs)
            if row_index == 0:
                axis.set_title(label, fontsize=10, fontweight="bold")
            if column == 0:
                axis.text(-0.11, 0.5, METRICS[metric][0], rotation=90, va="center", ha="center", transform=axis.transAxes, fontsize=9.5, fontweight="bold")
            axis.tick_params(labelsize=7)
        colorbar_axis = figure.add_subplot(grid[row_index, columns])
        colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="vertical")
        colorbar.set_label(METRICS[metric][1], fontsize=8, labelpad=3)
        colorbar.ax.tick_params(labelsize=7)
        forest = figure.add_subplot(grid[row_index, columns + 2])
        forest.axvline(0, color="#798493", linewidth=0.8)
        for position, (contrast_label, _, _) in enumerate(contrasts):
            key = next(name for name, pair in {**RESPONSES, **DIRECT}.items() if pair == (contrasts[position][1], contrasts[position][2]))
            result = row_lookup[(key, metric, "ea_land")]
            mean = float(result["difference"])
            low = float(result["ci95_low"])
            high = float(result["ci95_high"])
            significant = float(result["p"]) < 0.05
            forest.errorbar(mean, position, xerr=[[mean - low], [high - mean]], fmt="o", color=colors[position],
                            markerfacecolor=colors[position] if significant else "white", markeredgewidth=1.2,
                            markersize=5.5, capsize=3)
        forest.set_yticks([])
        forest.set_ylim(columns - 0.5, -0.5)
        forest.set_xlabel(METRICS[metric][1], fontsize=8)
        if row_index == 0:
            forest.set_title("EA land mean", fontsize=10, fontweight="bold")
        forest.tick_params(axis="x", labelsize=7)
        for side in ("top", "right", "left"):
            forest.spines[side].set_visible(False)
        layout_pairs.append((colorbar_axis, forest))
    figure.suptitle(title + "\nDots: unadjusted grid-cell Welch p < 0.05; exploratory", fontsize=11)
    figure.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.05)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for colorbar_axis, forest in layout_pairs:
        if colorbar_axis.get_window_extent(renderer).overlaps(forest.get_window_extent(renderer)):
            raise RuntimeError("figure colorbar overlaps EA-land forest axis")
    output = HERE / filename
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def build_figures(maps, reference, masks, response_rows, direct_rows):
    all_rows = response_rows + direct_rows
    specifications = [
        (
            [("Δ(BC+SO2)", "BCSO2", "CTRLNS"), ("Δ(CO2)", "CO2", "CTRLNS")],
            ("tas", "huss"), "maps_primary_tq.png", "Fixed-SST primary temperature and humidity responses",
        ),
        (
            [("Δ(BC)", "BC", "CTRLNS"), ("Δ(SO2)", "SO2", "CTRLNS"), ("Δ(BC+SO2)", "BCSO2", "CTRLNS")],
            ("tas", "huss", "rh", "hfss", "hfls"), "maps_species_climate.png", "Species-separated near-surface responses",
        ),
        (
            [("Δ(BC+SO2+SST)", "BCSO2_SST", "CTRLNS"), ("BC+SO2+SST - BC+SO2", "BCSO2_SST", "BCSO2")],
            ("tas", "huss", "rh"), "maps_sst_addition.png", "Prescribed-SST experiment and direct SST addition",
        ),
        (
            [("Δ(BC)", "BC", "CTRLNS"), ("Δ(SO2)", "SO2", "CTRLNS"), ("Δ(BC+SO2)", "BCSO2", "CTRLNS")],
            ("swnet", "lwnet", "hfss", "hfls"), "maps_surface_fluxes.png", "Surface radiative and turbulent flux responses",
        ),
    ]
    paths = [build_map_forest_figure(maps, reference, masks, all_rows, *specification) for specification in specifications]
    return {path.name: sha256(path) for path in paths}


def legacy_reproduction(response_rows):
    old_path = HERE.parents[1] / "figure_list_refresh_20260916" / "formal_summary.csv"
    with old_path.open(newline="") as stream:
        old = {(row["case"], row["variable"]): row for row in csv.DictReader(stream)}
    lookup = {(row["contrast"], row["metric"], row["region"]): row for row in response_rows}
    rows = []
    for case in ("BCSO2", "CO2"):
        for metric in ("tas", "huss", "swnet"):
            new = lookup[(f"{case}-CTRLNS", metric, "ea_land")]
            previous = old[(case, metric)]
            error = float(new["difference"]) - float(previous["mean"])
            rows.append({
                "case": case,
                "metric": metric,
                "old_difference": previous["mean"],
                "new_difference": new["difference"],
                "absolute_error": abs(error),
                "tolerance": 1e-6,
                "status": "PASS" if abs(error) <= 1e-6 else "FAIL",
            })
    write_csv(HERE / "legacy_reproduction.csv", rows)
    return rows


def run_outputs():
    maps, reference, masks, registry = load_climate_data()
    series, response_rows, direct_rows = build_series_and_main_tables(maps, reference, masks, registry)
    additivity_rows = build_additivity(series)
    sensitivity_rows, autocorrelation_rows, robustness_rows = build_robustness(series)
    time_rows = build_time_diagnostics(series)
    decomposition_rows, closure = build_humidity_decomposition(maps, reference, masks)
    sst_rows = build_sst_pathway(maps, reference, masks, series)
    association_rows = build_spatial_associations(maps, masks)
    legacy_rows = legacy_reproduction(response_rows)
    figure_hashes = build_figures(maps, reference, masks, response_rows, direct_rows)
    validation = {
        "method_version": "session3-climate-response-v1",
        "cache_contract": {
            "grims_method": "session1-grims-monthly-v1",
            "grims_entries": 120,
            "chemistry_method": "chem-monthly-cache-v1",
            "reduction_mask_source": reference["reduction_source"],
            "session2_absorption_cache": str(HERE.parent / "02_chem_radiation" / "absorption_radiation_jja.npz"),
        },
        "mask_cells": {key: int(value.sum()) for key, value in masks.items()},
        "counts": {
            "annual_series": len(EXPERIMENTS) * len(METRICS) * 5 * len(YEARS),
            "response_summary": len(response_rows),
            "direct_contrasts": len(direct_rows),
            "additivity_summary": len(additivity_rows),
            "sensitivity_summary": len(sensitivity_rows),
            "autocorrelation_summary": len(autocorrelation_rows),
            "robustness_summary": len(robustness_rows),
            "time_diagnostics": len(time_rows),
            "humidity_decomposition": len(decomposition_rows),
            "sst_pathway": len(sst_rows),
            "spatial_associations": len(association_rows),
        },
        "humidity_decomposition_max_abs_closure_kg_kg": closure,
        "legacy_reproduction_max_abs_error": max(row["absolute_error"] for row in legacy_rows),
        "legacy_reproduction_all_pass": all(row["status"] == "PASS" for row in legacy_rows),
        "block_bootstrap": {
            "block_length_years": 2,
            "repetitions": 20000,
            "seed": 20260921,
            "rule": "independent circular blocks by experiment",
            "limit": "20-year records provide sensitivity, not asymptotic certainty",
        },
        "map_grid_tests": "Welch p<0.05 without multiple-testing correction; exploratory stippling only",
        "figures": figure_hashes,
        "provenance_limit": "SO2 and BCSO2_SST climate1 production executable hash and climate1/climate2 source-option equivalence remain unverified",
        "status": "PASS" if all(row["status"] == "PASS" for row in legacy_rows) and closure < 1e-12 else "FAIL",
    }
    (HERE / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": validation["status"], "counts": validation["counts"], "closure": closure}, indent=2))
    return validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("outputs",), nargs="?", default="outputs")
    parser.parse_args()
    run_outputs()


if __name__ == "__main__":
    main()

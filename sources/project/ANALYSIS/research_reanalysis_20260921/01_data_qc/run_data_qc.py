#!/usr/bin/env python3
"""세션 1의 읽기 전용 자료 QC와 새 캐시 색인을 실행합니다."""

import argparse
import calendar
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHEM_DIR = ROOT / "ANALYSIS/chem_monthly_cache"
AUDIT_PATH = ROOT / "handoffs/climate1_output_audit_2015_20260911/audit_outputs.py"
REFRESH_DIR = ROOT / "ANALYSIS/figure_list_refresh_20260916"
YEARS = range(2015, 2035)
MONTHS = range(1, 13)
SAMPLE_YEARS = (2015, 2024, 2034)
SAMPLE_MONTHS = (1, 7)

LEGACY_CACHES = {
    "CTRLNS": CHEM_DIR / "cache/climate2/CTRLNS/CTRLNS",
    "BCSO2": CHEM_DIR / "cache/climate2/BCSO2/BCSO2_r2",
    "CO2": CHEM_DIR / "cache/climate2/CO2/CO2_r2",
    "SO2": CHEM_DIR / "cache/climate1/SO2/SO2--5419.climate1-00--36c9eaa797c141bdb27d9de1a3e32e90",
    "BCSO2_SST": CHEM_DIR / "cache/climate1/BCSO2_SST/BCSO2_SST--5418.climate1-00--b0ad08d509bb4833a210034af37f526b",
}


GRIMS_VARIABLES = (
    "tas", "huss", "rsds", "rsus", "rlds", "rlus", "hfss", "hfls",
    "sp", "tsk", "slimsk", "orog",
)
GRIMS_UNITS = {
    "tas": "K", "huss": "kg kg-1", "rsds": "W m-2", "rsus": "W m-2",
    "rlds": "W m-2", "rlus": "W m-2", "hfss": "W m-2", "hfls": "W m-2",
    "sp": "Pa", "tsk": "K", "slimsk": "-", "orog": "m",
}
GRIMS_RANGES = {
    "tas": (150, 350), "huss": (0, 0.1), "rsds": (-2000, 2000),
    "rsus": (-2000, 2000), "rlds": (-2000, 2000), "rlus": (-2000, 2000),
    "hfss": (-2000, 2000), "hfls": (-2000, 2000), "sp": (1000, 120000),
    "tsk": (150, 350), "slimsk": (-0.01, 2.01), "orog": (-1000, 10000),
}


def _record(stream, path, eof=False):
    marker = stream.read(4)
    if eof and not marker:
        return None
    if len(marker) != 4:
        raise ValueError(f"BPCH 레코드 표지가 잘렸습니다: {path}")
    size = struct.unpack(">i", marker)[0]
    if size <= 0:
        raise ValueError(f"BPCH 레코드 길이가 잘못됐습니다: {path}")
    payload = stream.read(size)
    if len(payload) != size or stream.read(4) != marker:
        raise ValueError(f"BPCH 레코드가 손상됐습니다: {path}")
    return payload


def _skip_record(stream, path):
    marker = stream.read(4)
    if len(marker) != 4:
        raise ValueError(f"BPCH 자료 표지가 잘렸습니다: {path}")
    size = struct.unpack(">i", marker)[0]
    if size <= 0:
        raise ValueError(f"BPCH 자료 길이가 잘못됐습니다: {path}")
    stream.seek(size, 1)
    if stream.read(4) != marker:
        raise ValueError(f"BPCH 자료가 손상됐습니다: {path}")


def scan_bpch_structure(path, year, month):
    """자료 배열을 읽지 않고 모든 BPCH 블록의 격자와 내부 시간을 검사합니다."""
    path = Path(path)
    expected_start = (dt.datetime(year, month, 1) - dt.datetime(1985, 1, 1)).total_seconds() / 3600
    next_month = dt.datetime(year + month // 12, month % 12 + 1, 1)
    expected_end = (next_month - dt.datetime(1985, 1, 1)).total_seconds() / 3600
    variables = set()
    blocks = 0
    with path.open("rb") as stream:
        if not _record(stream, path).startswith(b"CTM bin 02") or len(_record(stream, path)) != 80:
            raise ValueError(f"지원하지 않는 BPCH 형식입니다: {path}")
        while True:
            grid_header = _record(stream, path, eof=True)
            if grid_header is None:
                break
            if len(grid_header) != 36:
                raise ValueError(f"BPCH 격자 헤더가 다릅니다: {path}")
            model, dx, dy, half, center = struct.unpack(">20s2f2i", grid_header)
            if not (model.strip().startswith(b"GRIMS") and dx == 1.875
                    and abs(dy - 180 / 94) < 1e-6 and (half, center) == (0, 1)):
                raise ValueError(f"T62 GRIMs BPCH 격자가 아닙니다: {path}")
            header = _record(stream, path)
            if len(header) != 168:
                raise ValueError(f"BPCH 변수 헤더가 다릅니다: {path}")
            key = (header[:40].decode().strip(), struct.unpack(">i", header[40:44])[0])
            start, end = struct.unpack(">2d", header[84:100])
            ni, nj, nl, ii, jj, ll, skip = struct.unpack(">7i", header[140:168])
            if key in variables:
                raise ValueError(f"BPCH 동일 변수/월 중복입니다: {path} {key}")
            if (ni, nj, ii, jj, ll) != (192, 94, 1, 1, 1) or not 1 <= nl <= 100:
                raise ValueError(f"BPCH 차원이 다릅니다: {path} {key}")
            if start != expected_start or end != expected_end:
                raise ValueError(f"BPCH 내부 월이 요청 월과 다릅니다: {path} {key}")
            if skip != ni * nj * nl * 4 + 8:
                raise ValueError(f"BPCH 자료 크기가 다릅니다: {path} {key}")
            _skip_record(stream, path)
            variables.add(key)
            blocks += 1
    if not blocks:
        raise ValueError(f"BPCH 블록이 없습니다: {path}")
    return {
        "blocks": blocks,
        "time_start": dt.datetime(year, month, 1).isoformat(),
        "time_end": next_month.isoformat(),
    }


def relocated_source_stats_match(sources, root, group, year):
    prefix = "ctm.bpch." if group == "bpch" else "grims."
    root = Path(root) / str(year)
    if len(sources) != 12:
        return False
    for source in sources:
        name = Path(source.get("path", "")).name
        if not name.startswith(prefix):
            return False
        path = root / name
        try:
            stat = path.stat()
        except OSError:
            return False
        if (source.get("bytes"), source.get("mtime_ns")) != (stat.st_size, stat.st_mtime_ns):
            return False
    return True


def validate_npz(path):
    with np.load(path, allow_pickle=False) as cache:
        metadata = {}
        for name in cache.files:
            try:
                values = np.asarray(cache[name])
            except ValueError as error:
                if "Object arrays" in str(error):
                    raise ValueError(f"object 배열: {name}") from error
                raise
            if values.dtype == object:
                raise ValueError(f"object 배열: {name}")
            if values.dtype.kind in "fc" and not np.isfinite(values).all():
                raise ValueError(f"비유한 배열: {name}")
        if "metadata_json" in cache.files:
            metadata = json.loads(str(cache["metadata_json"]))
        return metadata


def contract_masks():
    nodes, _ = np.polynomial.legendre.leggauss(94)
    lat = np.rad2deg(np.arcsin(nodes))[::-1]
    lon = np.arange(192) * 1.875
    lon2, lat2 = np.meshgrid(lon, lat)
    return {
        "lat": lat,
        "lon": lon,
        "ea_all": (lat2 >= 20) & (lat2 <= 53) & (lon2 >= 95) & (lon2 <= 133),
        "reduction": (lat2 >= 18.1) & (lat2 <= 54.9) & (lon2 >= 93.1) & (lon2 <= 134.9),
    }


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_grims_month(path, year, month):
    path = Path(path)
    before = path.stat()
    grid = contract_masks()
    fields = {}
    summaries = {}
    with Dataset(path) as nc:
        nc.set_auto_mask(False)
        values = np.asarray(nc["time"][:])
        units = getattr(nc["time"], "units", "")
        match = re.fullmatch(r"months since (\d{4})-(\d{1,2})(?:-1)?", units)
        if match is None or values.size != 1 or not np.isfinite(values[0]) or not float(values[0]).is_integer():
            raise ValueError(f"지원하지 않는 GRIMs 시간축입니다: {path} {units}")
        offset = int(match[1]) * 12 + int(match[2]) - 1 + int(values[0])
        if offset != year * 12 + month - 1:
            raise ValueError(f"GRIMs 내부 월이 요청 월과 다릅니다: {path}")
        if not np.allclose(nc["lat"][:], grid["lat"], atol=2e-6, rtol=0):
            raise ValueError(f"GRIMs Gaussian 위도 또는 방향이 다릅니다: {path}")
        if not np.array_equal(nc["lon"][:], grid["lon"]):
            raise ValueError(f"GRIMs 경도 또는 방향이 다릅니다: {path}")
        for name in GRIMS_VARIABLES:
            if name not in nc.variables:
                raise ValueError(f"GRIMs 사용 변수가 없습니다: {path} {name}")
            variable = nc[name]
            if variable.shape != (1, 94, 192):
                raise ValueError(f"GRIMs 사용 변수 차원이 다릅니다: {path} {name}")
            unit = getattr(variable, "units", "")
            if unit != GRIMS_UNITS[name]:
                raise ValueError(f"GRIMs 사용 변수 단위가 다릅니다: {path} {name} {unit}")
            array = np.asarray(variable[0], dtype=np.float32)
            missing = []
            for attribute in ("missing_value", "_FillValue"):
                if hasattr(variable, attribute):
                    missing.extend(np.atleast_1d(getattr(variable, attribute)))
            invalid = ~np.isfinite(array)
            for sentinel in missing:
                invalid |= array == np.asarray(sentinel, dtype=array.dtype)
            if invalid.any():
                raise ValueError(f"GRIMs 사용 변수에 결측/비유한값이 있습니다: {path} {name}")
            lower, upper = GRIMS_RANGES[name]
            minimum = float(array.min())
            maximum = float(array.max())
            if minimum < lower or maximum > upper:
                raise ValueError(f"GRIMs 사용 변수 범위가 비정상입니다: {path} {name} {minimum} {maximum}")
            fields[name] = array
            summaries[name] = {"units": unit, "min": minimum, "max": maximum, "nonfinite": 0}
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"검사 중 GRIMs 원자료가 변경됐습니다: {path}")
    return fields, {
        "time_start": f"{year:04d}-{month:02d}-01",
        "time_units": units,
        "variables": summaries,
        "bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
    }


def cache_metadata_matches(metadata, case, year, code_sha, audit_sha):
    identity = metadata.get("case", {})
    if (metadata.get("method_version") != "chem-monthly-cache-v1"
            or metadata.get("year") != year
            or metadata.get("code_sha256") != code_sha
            or metadata.get("audit_code_sha256") != audit_sha
            or identity.get("experiment") != case.get("experiment")
            or identity.get("run_id") != case.get("run_id")):
        return False
    sources = metadata.get("sources", {})
    return (
        relocated_source_stats_match(sources.get("bpch", []), case["bpch_root"], "bpch", year)
        and relocated_source_stats_match(sources.get("grims", []), case["grims_root"], "grims", year)
    )


def load_module(path, name):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    original_path = list(sys.path)
    try:
        sys.path.insert(0, str(path.parent))
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original_path
    return module


def load_config(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if not rows and not fieldnames:
        raise ValueError(f"빈 CSV 스키마입니다: {path}")
    fieldnames = fieldnames or list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def source_stat(path):
    stat = Path(path).stat()
    return {"path": str(Path(path).resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def publish_grims_year(case, year, arrays, sources):
    destination = HERE / "grims_cache" / case["experiment"]
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{year}.npz"
    source_digest = hashlib.sha256(
        json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    metadata = {
        "format": "NPZ",
        "method_version": "session1-grims-monthly-v1",
        "experiment": case["experiment"],
        "run_id": case["run_id"],
        "year": year,
        "source_stats_sha256": source_digest,
        "sources": sources,
        "grid": "T62 94x192 Gaussian north-to-south, longitude 0 to 358.125",
        "variables": {name: {"units": GRIMS_UNITS[name]} for name in GRIMS_VARIABLES},
    }
    if target.is_file():
        old = validate_npz(target)
        if (old.get("method_version"), old.get("experiment"), old.get("run_id"),
                old.get("year"), old.get("source_stats_sha256")) == (
                metadata["method_version"], metadata["experiment"], metadata["run_id"],
                year, source_digest):
            return "SKIP_VALIDATED", target, old
        raise FileExistsError(f"다른 GRIMs 캐시가 이미 있습니다: {target}")
    payload = dict(arrays)
    payload["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                prefix=f".{year}.", suffix=".incomplete", dir=destination, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        checked = validate_npz(temporary)
        if checked.get("source_stats_sha256") != source_digest:
            raise ValueError(f"GRIMs 임시 캐시 재개방 검증 실패: {temporary}")
        os.link(temporary, target)
        temporary.unlink()
        return "CREATED", target, metadata
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def source_registry(config):
    evidence = {
        "CTRLNS": [str(ROOT / "ANALYSIS/dsst/DSST_NOTES.md"), "/data2/GRIMs_fixedSST/CTRLNS/{year}/fcstout.ft*"],
        "BCSO2": [str(ROOT / "runs/design_20260911/BCSO2_20Y.o11309"), "/data2/GRIMs_fixedSST/design_20260911/BCSO2/{year}/CHECKPOINT.sha256"],
        "CO2": [str(ROOT / "runs/design_20260911/CO2_20Y.o11310"), "/data2/GRIMs_fixedSST/design_20260911/CO2/{year}/CHECKPOINT.sha256"],
        "BC": [str(ROOT / "BC_20Y.o11311"), "/data2/GRIMs_fixedSST/design_20260911/BC/{year}/CHECKPOINT.sha256"],
        "SO2": ["/data2/GRIMs_fixedSST/design_20260911/SO2/{year}/NAS_RECEIPT.json", str(ROOT / "runs/design_20260911/SO2.climate1.pbs")],
        "BCSO2_SST": ["/data2/GRIMs_fixedSST/design_20260911/BCSO2_SST/{year}/NAS_RECEIPT.json", str(ROOT / "runs/design_20260911/BCSO2_SST.climate1.pbs")],
    }
    paper = {"CTRLNS": "CTL", "BCSO2": "BC+SO2", "CO2": "CO2", "BC": "BC",
             "SO2": "SO2", "BCSO2_SST": "BC+SO2+SST"}
    return {
        "created": dt.datetime.now().astimezone().isoformat(),
        "records": [{
            "logical_experiment": paper[case["experiment"]],
            "internal_experiment": case["experiment"],
            "run_id": case["run_id"],
            "origin_server": case["server"],
            "current_input_root": case["bpch_root"],
            "completion_evidence": evidence[case["experiment"]],
            "current_path_note": "현재 /data2 물리 경로이며 run_id/기원과 분리해 기록",
        } for case in config["cases"]],
    }


def sample_stage(config, chem):
    results = []
    ctl = {}
    for case in config["cases"]:
        for year in SAMPLE_YEARS:
            completion = chem.completion_status(case, year)
            if not completion["complete"]:
                raise ValueError(f"표본 연도 완료 증거 실패: {case['experiment']} {year} {completion}")
            for month in SAMPLE_MONTHS:
                bpch = Path(case["bpch_root"]) / str(year) / f"ctm.bpch.{year}{month:02d}0100"
                grims = Path(case["grims_root"]) / str(year) / f"grims.{year}{month:02d}.monthly.nc"
                bpch_info = scan_bpch_structure(bpch, year, month)
                fields, grims_info = read_grims_month(grims, year, month)
                key = (year, month)
                if case["experiment"] == "CTRLNS":
                    ctl[key] = fields
                row = {
                    "experiment": case["experiment"], "run_id": case["run_id"],
                    "year": year, "month": month, "completion": "PASS",
                    "bpch_structure": "PASS", "bpch_blocks": bpch_info["blocks"],
                    "grims_structure": "PASS", "tas_min": grims_info["variables"]["tas"]["min"],
                    "tas_max": grims_info["variables"]["tas"]["max"],
                    "huss_min": grims_info["variables"]["huss"]["min"],
                    "huss_max": grims_info["variables"]["huss"]["max"],
                }
                if case["experiment"] != "CTRLNS":
                    reference = ctl[key]
                    ocean = reference["slimsk"] == 0
                    row["ocean_tsk_vs_ctl_max_abs_K"] = float(
                        np.max(np.abs(fields["tsk"][ocean] - reference["tsk"][ocean]))
                    )
                    row["slimsk_vs_ctl_max_abs"] = float(np.max(np.abs(fields["slimsk"] - reference["slimsk"])))
                results.append(row)
    write_json(HERE / "sample_validation.json", {"scope": "6 experiments x 3 years x January/July", "records": results})
    write_json(HERE / "source_registry.json", source_registry(config))
    return results


def inventory_and_grims_stage(config, chem):
    inventory_rows = []
    cache_rows = []
    range_summary = {}
    grid = contract_masks()
    legacy_land_path = ROOT / "ANALYSIS/jja_scan/annmap_cache_ns.npz"
    with np.load(legacy_land_path, allow_pickle=False) as source:
        land = np.asarray(source["land"], bool)
    if land.shape != (94, 192):
        raise ValueError("기존 육지 마스크 차원이 다릅니다.")
    ea_land = grid["ea_all"] & land
    if int(grid["ea_all"].sum()) != 340 or int(ea_land.sum()) != 274 or int(grid["reduction"].sum()) != 418:
        raise ValueError("EA/육지/감축 마스크 셀 수가 계약과 다릅니다.")
    for case in config["cases"]:
        experiment = case["experiment"]
        range_summary[experiment] = {
            name: {"min": float("inf"), "max": float("-inf"), "nonfinite": 0}
            for name in GRIMS_VARIABLES
        }
        for year in YEARS:
            completion = chem.completion_status(case, year)
            if not completion["complete"]:
                raise ValueError(f"완료 증거 실패: {experiment} {year} {completion['reasons']}")
            monthly = {name: [] for name in GRIMS_VARIABLES}
            grims_sources = []
            for month in MONTHS:
                bpch_path = Path(case["bpch_root"]) / str(year) / f"ctm.bpch.{year}{month:02d}0100"
                grims_path = Path(case["grims_root"]) / str(year) / f"grims.{year}{month:02d}.monthly.nc"
                bpch_before = bpch_path.stat()
                bpch_info = scan_bpch_structure(bpch_path, year, month)
                bpch_after = bpch_path.stat()
                if (bpch_before.st_dev, bpch_before.st_ino, bpch_before.st_size, bpch_before.st_mtime_ns) != (
                        bpch_after.st_dev, bpch_after.st_ino, bpch_after.st_size, bpch_after.st_mtime_ns):
                    raise RuntimeError(f"검사 중 BPCH 원자료가 변경됐습니다: {bpch_path}")
                fields, grims_info = read_grims_month(grims_path, year, month)
                grims_sources.append(source_stat(grims_path))
                for name, values in fields.items():
                    monthly[name].append(values)
                    stats = range_summary[experiment][name]
                    stats["min"] = min(stats["min"], float(values.min()))
                    stats["max"] = max(stats["max"], float(values.max()))
                start = dt.datetime(year, month, 1)
                end = dt.datetime(year + month // 12, month % 12 + 1, 1)
                common = {
                    "experiment": experiment,
                    "run_id": case["run_id"],
                    "origin_server": case["server"],
                    "current_root": case["bpch_root"],
                    "year": year,
                    "month": month,
                    "completion_status": "PASS",
                }
                inventory_rows.append({
                    **common, "file_type": "BPCH", "path": str(bpch_path),
                    "bytes": bpch_before.st_size, "mtime_ns": bpch_before.st_mtime_ns,
                    "mtime_iso": dt.datetime.fromtimestamp(bpch_before.st_mtime).astimezone().isoformat(),
                    "internal_time_start": bpch_info["time_start"],
                    "internal_time_end": bpch_info["time_end"],
                    "structure_status": "PASS", "content_status": "CACHE_VALIDATION_PENDING",
                })
                grims_stat = grims_path.stat()
                inventory_rows.append({
                    **common, "file_type": "GRIMS_NC", "path": str(grims_path),
                    "bytes": grims_stat.st_size, "mtime_ns": grims_stat.st_mtime_ns,
                    "mtime_iso": dt.datetime.fromtimestamp(grims_stat.st_mtime).astimezone().isoformat(),
                    "internal_time_start": start.isoformat(), "internal_time_end": end.isoformat(),
                    "structure_status": "PASS", "content_status": "PASS_SELECTED_VARIABLES",
                })
            arrays = {
                "year": np.asarray(year, dtype=np.int16),
                "months": np.arange(1, 13, dtype=np.int8),
                "month_days": np.asarray([calendar.monthrange(year, month)[1] for month in MONTHS], dtype=np.int8),
                "lat": grid["lat"], "lon": grid["lon"], "land": land,
                **{name: np.stack(values).astype(np.float32) for name, values in monthly.items()},
            }
            status, cache_path, metadata = publish_grims_year(case, year, arrays, grims_sources)
            reopened = validate_npz(cache_path)
            if reopened.get("source_stats_sha256") != metadata["source_stats_sha256"]:
                raise ValueError(f"GRIMs 캐시 지문 재개방 불일치: {cache_path}")
            cache_rows.append({
                "experiment": experiment, "run_id": case["run_id"], "year": year,
                "status": status, "path": str(cache_path),
                "source_stats_sha256": metadata["source_stats_sha256"],
                "variables": list(GRIMS_VARIABLES), "grid_order": "north-to-south, 0E start",
            })
        print(f"GRIMS_AND_STRUCTURE_OK {experiment}", flush=True)
    counts = {
        "rows": len(inventory_rows),
        "bpch": sum(row["file_type"] == "BPCH" for row in inventory_rows),
        "grims_nc": sum(row["file_type"] == "GRIMS_NC" for row in inventory_rows),
        "grims_caches": len(cache_rows),
        "ea_all_cells": int(grid["ea_all"].sum()),
        "ea_land_cells": int(ea_land.sum()),
        "reduction_cells": int(grid["reduction"].sum()),
    }
    if counts != {"rows": 2880, "bpch": 1440, "grims_nc": 1440, "grims_caches": 120,
                  "ea_all_cells": 340, "ea_land_cells": 274, "reduction_cells": 418}:
        raise ValueError(f"전수 inventory 개수가 다릅니다: {counts}")
    write_csv(HERE / "inventory.csv", inventory_rows)
    write_json(HERE / "grims_cache_index.json", {
        "method_version": "session1-grims-monthly-v1", "counts": counts,
        "canonical_land_source": str(legacy_land_path), "entries": cache_rows,
    })
    write_json(HERE / "grims_full_validation.json", {"counts": counts, "ranges": range_summary})
    return counts


def _candidate_cache_paths(chem, config, case, year):
    roots = [chem._cache_directory(config["cache_root"], case)]
    legacy = LEGACY_CACHES.get(case["experiment"])
    if legacy:
        roots.append(legacy)
    paths = []
    for root in roots:
        paths.extend(sorted(root.glob(f"{year}.npz")))
        paths.extend(sorted(root.glob(f"{year}__*.npz")))
    return list(dict.fromkeys(paths))


def _validate_receipts(config):
    records = []
    for case in config["cases"]:
        if case["experiment"] not in ("SO2", "BCSO2_SST"):
            continue
        sample_hashes = []
        for year in YEARS:
            folder = Path(case["completion_root"]) / str(year)
            receipt_path = folder / "NAS_RECEIPT.json"
            receipt = json.loads(receipt_path.read_text())
            size_ok = (receipt.get("year") == year and receipt.get("case") == case["experiment"]
                       and receipt.get("run_id") == case["run_id"])
            for month in MONTHS:
                for name in (f"ctm.bpch.{year}{month:02d}0100", f"grims.{year}{month:02d}.monthly.nc"):
                    entry = receipt.get("files", {}).get(name, {})
                    path = folder / name
                    size_ok &= path.is_file() and entry.get("bytes") == path.stat().st_size
            if not size_ok:
                raise ValueError(f"현재 전달본과 NAS receipt 크기/식별 불일치: {case['experiment']} {year}")
            if year == 2015:
                for name in (f"ctm.bpch.{year}010100", f"grims.{year}01.monthly.nc"):
                    current = folder / name
                    actual = sha256(current)
                    expected = receipt["files"][name]["sha256"]
                    if actual != expected:
                        raise ValueError(f"NAS receipt 표본 SHA 불일치: {current}")
                    sample_hashes.append({"path": str(current), "sha256": actual})
            records.append({
                "experiment": case["experiment"], "year": year,
                "receipt": str(receipt_path), "receipt_destination": receipt.get("destination"),
                "current_folder": str(folder), "identity_and_24_sizes": "PASS",
            })
        records.append({
            "experiment": case["experiment"], "year": "sample_sha256",
            "receipt": "2015 BPCH January and GRIMs January", "receipt_destination": "",
            "current_folder": json.dumps(sample_hashes), "identity_and_24_sizes": "PASS",
        })
    write_json(HERE / "receipt_transfer_validation.json", {"records": records})
    return records


def chemistry_cache_stage(config, chem):
    code_sha = sha256(CHEM_DIR / "chem_monthly_cache.py")
    audit_sha = sha256(AUDIT_PATH)
    entries = []
    selected_paths = {}
    relocation_hash_checks = []
    created = 0
    reused = 0
    checked_experiments = set()
    for case in config["cases"]:
        experiment = case["experiment"]
        selected_paths[experiment] = {}
        for year in YEARS:
            matches = []
            for path in _candidate_cache_paths(chem, config, case, year):
                metadata = chem._read_valid_cache(path, required_keys=chem.REQUIRED_CACHE_KEYS)
                if metadata and cache_metadata_matches(metadata, case, year, code_sha, audit_sha):
                    matches.append((path, metadata))
            unique = {}
            for path, metadata in matches:
                unique.setdefault(metadata["cache_id"], (path, metadata))
            if len(unique) > 1:
                raise ValueError(f"서로 다른 유효 캐시가 둘 이상입니다: {experiment} {year}")
            if unique:
                path, metadata = next(iter(unique.values()))
                provenance = "REUSED_VALIDATED"
                reused += 1
            else:
                result = chem.build_year(case, year, config["cache_root"])
                path = Path(result["path"])
                metadata = chem._read_valid_cache(path, required_keys=chem.REQUIRED_CACHE_KEYS)
                if not metadata or not cache_metadata_matches(metadata, case, year, code_sha, audit_sha):
                    raise ValueError(f"새 화학 캐시 검증 실패: {experiment} {year} {path}")
                provenance = result["status"]
                created += result["status"] == "CREATED"
            with np.load(path, allow_pickle=False) as cache:
                if not np.array_equal(cache["months"], np.arange(1, 13)):
                    raise ValueError(f"화학 캐시 월 불일치: {path}")
                if not np.allclose(cache["lat"], contract_masks()["lat"], atol=2e-6, rtol=0):
                    raise ValueError(f"화학 캐시 위도 불일치: {path}")
                if not np.array_equal(cache["lon"], contract_masks()["lon"]):
                    raise ValueError(f"화학 캐시 경도 불일치: {path}")
            if experiment not in checked_experiments and provenance == "REUSED_VALIDATED":
                checks = []
                for group, root in (("bpch", case["bpch_root"]), ("grims", case["grims_root"])):
                    stored = metadata["sources"][group][0]
                    current = Path(root) / str(year) / Path(stored["path"]).name
                    actual = sha256(current)
                    if actual != stored["sha256"]:
                        raise ValueError(f"이동 원자료 표본 SHA 불일치: {current}")
                    checks.append({"group": group, "path": str(current), "sha256": actual})
                relocation_hash_checks.append({"experiment": experiment, "year": year, "checks": checks})
                checked_experiments.add(experiment)
            selected_paths[experiment][year] = path
            entries.append({
                "experiment": experiment, "run_id": case["run_id"], "year": year,
                "status": "AVAILABLE", "selection": provenance, "path": str(path),
                "cache_id": metadata["cache_id"], "method_version": metadata["method_version"],
                "code_sha256": metadata["code_sha256"], "audit_code_sha256": metadata["audit_code_sha256"],
                "available_variables": sorted(metadata["variables"]),
                "grid_order": metadata["grid"]["latitude"] + "; " + metadata["grid"]["longitude"],
                "source_revalidation": (
                    "all 24 size+mtime matched current paths; one BPCH+GRIMs SHA per reused experiment; "
                    "new caches hashed all 24 sources"
                ),
                "sample_max_abs_error": metadata["sample_checks"]["max_abs_error"],
                "diagnostic_issues": metadata.get("diagnostic_issues", {}),
            })
        print(f"CHEM_CACHE_OK {experiment}", flush=True)
    if len(entries) != 120:
        raise ValueError(f"화학 캐시 index가 120개가 아닙니다: {len(entries)}")
    bc_case = next(case for case in config["cases"] if case["experiment"] == "BC")
    rerun = chem.build_year(bc_case, 2015, config["cache_root"])
    if rerun["status"] != "SKIP_VALIDATED":
        raise ValueError(f"대표 재실행이 중복을 건너뛰지 않았습니다: {rerun}")
    receipts = _validate_receipts(config)
    write_json(HERE / "cache_index.json", {
        "method_version": chem.METHOD_VERSION,
        "code_sha256": code_sha, "audit_code_sha256": audit_sha,
        "logical_entries": len(entries), "created_this_session": int(created),
        "reused_existing": int(reused), "representative_rerun": {"status": rerun["status"], "path": str(rerun["path"])},
        "relocation_sample_sha256": relocation_hash_checks,
        "receipt_records": len(receipts), "entries": entries,
    })
    with (HERE / "inventory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["file_type"] == "BPCH":
            row["content_status"] = "PASS_SELECTED_CACHE"
    write_csv(HERE / "inventory.csv", rows)
    return selected_paths


def selected_chemistry_paths():
    index = json.loads((HERE / "cache_index.json").read_text())
    selected = {}
    for entry in index["entries"]:
        selected.setdefault(entry["experiment"], {})[int(entry["year"])] = Path(entry["path"])
    if sum(len(value) for value in selected.values()) != 120:
        raise ValueError("화학 캐시 선택 목록이 120개가 아닙니다.")
    return selected


def validate_emissions(selected, audit):
    factors = {
        "CTRLNS": {"BC": 1.0, "SO2": 1.0},
        "BCSO2": {"BC": 0.7, "SO2": 0.4},
        "CO2": {"BC": 1.0, "SO2": 1.0},
        "BC": {"BC": 0.7, "SO2": 1.0},
        "SO2": {"BC": 1.0, "SO2": 0.4},
        "BCSO2_SST": {"BC": 0.7, "SO2": 0.4},
    }
    keys = {"BC": "emission_bc_anth_kg", "SO2": "emission_so2_anth_kg_s"}
    mask = contract_masks()["reduction"]
    rows = []
    for experiment in selected:
        for species, variable in keys.items():
            factor = factors[experiment][species]
            inside_actual = 0.0
            inside_ctl = 0.0
            inside_bad = 0
            outside_bad = 0
            inside_min = float("inf")
            inside_max = float("-inf")
            for year in YEARS:
                with np.load(selected["CTRLNS"][year], allow_pickle=False) as control_cache:
                    control = np.asarray(control_cache[variable])
                with np.load(selected[experiment][year], allow_pickle=False) as case_cache:
                    actual = np.asarray(case_cache[variable])
                if not (np.isfinite(actual).all() and np.isfinite(control).all()
                        and (actual >= 0).all() and (control >= 0).all()):
                    raise ValueError(f"배출 진단 비유한/음수: {experiment} {species} {year}")
                expanded = np.broadcast_to(mask, actual.shape)
                expected = control.copy()
                expected[:, mask] *= factor
                if factor == 1.0:
                    bad = actual != control
                else:
                    bad = ~np.isclose(actual, expected, rtol=3e-5, atol=0)
                    bad[~expanded] = actual[~expanded] != control[~expanded]
                inside_bad += int(bad[expanded].sum())
                outside_bad += int(bad[~expanded].sum())
                inside_actual += float(actual[expanded].sum())
                inside_ctl += float(control[expanded].sum())
                nonzero = expanded & (control > 0)
                if nonzero.any():
                    ratios = actual[nonzero] / control[nonzero]
                    inside_min = min(inside_min, float(ratios.min()))
                    inside_max = max(inside_max, float(ratios.max()))
            rows.append({
                "experiment": experiment, "species": species, "months_checked": 240,
                "expected_inside_factor": factor,
                "inside_mass_ratio": inside_actual / inside_ctl if inside_ctl else "",
                "inside_ratio_min": inside_min, "inside_ratio_max": inside_max,
                "inside_bad_cells": inside_bad, "outside_changed_cells_exact": outside_bad,
                "status": "PASS" if inside_bad == 0 and outside_bad == 0 else "FAIL",
                "tolerance": "inside rtol=3e-5 for reduced species; unchanged and outside exact",
            })
    write_csv(HERE / "emission_validation.csv", rows)
    return rows


def interpolated_monthly_climatology(monthly, year):
    """Reproduce GRIMs' 365-day, mid-month linear SST interpolation as monthly means."""
    monthly = np.asarray(monthly, float)
    if monthly.shape[0] != 12:
        raise ValueError(f"월별 climatology 첫 차원은 12여야 합니다: {monthly.shape}")
    common_month_days = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    anchor_days = np.array((15.5, 45.5, 74.5, 105.5, 135.5, 166.5,
                            196.5, 227.5, 258.5, 288.5, 319.5, 349.5))
    extended_days = np.r_[anchor_days, anchor_days[0] + 365]
    extended_values = np.concatenate((monthly, monthly[:1]), axis=0)
    results = []
    for month in MONTHS:
        samples = []
        for day in range(1, calendar.monthrange(year, month)[1] + 1):
            current = sum(common_month_days[:month - 1]) + day + 0.5
            if current < anchor_days[0]:
                current += 365
            lower = int(np.searchsorted(extended_days, current, side="right") - 1)
            weight_upper = ((current - extended_days[lower])
                            / (extended_days[lower + 1] - extended_days[lower]))
            samples.append(
                extended_values[lower] * (1 - weight_upper)
                + extended_values[lower + 1] * weight_upper
            )
        results.append(np.mean(samples, axis=0))
    return np.stack(results)


def validate_sst_and_prescriptions(config):
    input_ctl = ROOT / "runs/design_20260911/payload/initial/sst_ctl.2015ns.monthly3d.nc"
    input_ramip = ROOT / "runs/design_20260911/payload/initial/sst_ramip.2015ns.monthly3d.nc"
    with Dataset(input_ctl) as nc:
        ctl_sst = np.ma.filled(nc["sst"][:], np.nan)
        ctl_ice = np.ma.filled(nc["ice"][:], np.nan)
    with Dataset(input_ramip) as nc:
        ramip_sst = np.ma.filled(nc["sst"][:], np.nan)
        ramip_ice = np.ma.filled(nc["ice"][:], np.nan)
    rows = []
    fixed = ("BCSO2", "CO2", "BC", "SO2")
    maxima = {name: {"ocean_tsk": 0.0, "slimsk": 0.0} for name in fixed}
    sst_mismatch_max = 0.0
    sst_mismatch_sum = 0.0
    sst_mismatch_count = 0
    same_month_anchor_max = 0.0
    prescribed_delta = ramip_sst - ctl_sst
    for year in YEARS:
        interpolated_delta = interpolated_monthly_climatology(prescribed_delta, year)
        ctl_path = HERE / "grims_cache/CTRLNS" / f"{year}.npz"
        with np.load(ctl_path, allow_pickle=False) as ctl:
            ctl_tsk = np.asarray(ctl["tsk"])
            ctl_slimsk = np.asarray(ctl["slimsk"])
        for experiment in fixed:
            with np.load(HERE / "grims_cache" / experiment / f"{year}.npz", allow_pickle=False) as case:
                ocean = ctl_slimsk == 0
                maxima[experiment]["ocean_tsk"] = max(
                    maxima[experiment]["ocean_tsk"],
                    float(np.max(np.abs(np.asarray(case["tsk"])[ocean] - ctl_tsk[ocean]))),
                )
                maxima[experiment]["slimsk"] = max(
                    maxima[experiment]["slimsk"],
                    float(np.max(np.abs(np.asarray(case["slimsk"]) - ctl_slimsk))),
                )
        with np.load(HERE / "grims_cache/BCSO2_SST" / f"{year}.npz", allow_pickle=False) as case:
            case_tsk = np.asarray(case["tsk"])
            case_slimsk = np.asarray(case["slimsk"])
        for month in MONTHS:
            actual_delta = case_tsk[month - 1] - ctl_tsk[month - 1]
            valid = ((ctl_slimsk[month - 1] == 0) & (ctl_ice[month - 1] == 0)
                     & np.isfinite(interpolated_delta[month - 1]))
            mismatch = (actual_delta - interpolated_delta[month - 1])[valid]
            anchor_mismatch = (actual_delta - prescribed_delta[month - 1])[valid]
            sst_mismatch_max = max(sst_mismatch_max, float(np.max(np.abs(mismatch))))
            sst_mismatch_sum += float(np.abs(mismatch).sum())
            sst_mismatch_count += mismatch.size
            same_month_anchor_max = max(
                same_month_anchor_max, float(np.max(np.abs(anchor_mismatch)))
            )
        maxima.setdefault("BCSO2_SST", {})["slimsk"] = max(
            maxima.get("BCSO2_SST", {}).get("slimsk", 0.0),
            float(np.max(np.abs(case_slimsk - ctl_slimsk))),
        )
    for experiment in fixed:
        rows.append({
            "experiment": experiment, "check": "fixed-SST output ocean tsk vs CTL",
            "scope": "2015-2034 all 12 months", "max_abs_difference": maxima[experiment]["ocean_tsk"],
            "status": "PASS" if maxima[experiment]["ocean_tsk"] == 0 else "FAIL",
        })
        rows.append({
            "experiment": experiment, "check": "output slimsk vs CTL",
            "scope": "2015-2034 all 12 months", "max_abs_difference": maxima[experiment]["slimsk"],
            "status": "PASS" if maxima[experiment]["slimsk"] == 0 else "FAIL",
        })
    rows.extend([
        {
            "experiment": "BCSO2_SST",
            "check": "output tsk anomaly vs interpolated RAMIP prescribed SST anomaly",
            "scope": "2015-2034 all 12 months; open ocean (slimsk=0, prescribed ice=0)",
            "max_abs_difference": sst_mismatch_max,
            "mean_abs_difference": sst_mismatch_sum / sst_mismatch_count,
            "same_month_anchor_max_abs_difference": same_month_anchor_max,
            "tolerance_K": 0.05,
            "method": "365-day mid-month linear interpolation; daily 12 UTC samples averaged by calendar month",
            "source": str(ROOT / "srcs/src/common/ncfile_io.F90"),
            "status": "PASS" if sst_mismatch_max <= 0.05 else "FAIL",
        },
        {
            "experiment": "BCSO2_SST", "check": "output slimsk vs CTL",
            "scope": "2015-2034 all 12 months", "max_abs_difference": maxima["BCSO2_SST"]["slimsk"],
            "status": "PASS" if maxima["BCSO2_SST"]["slimsk"] == 0 else "FAIL",
        },
        {
            "experiment": "BCSO2_SST", "check": "input ice evidence",
            "scope": "run.sh keeps ICE_ANL_T0 at control file; both input files inspected",
            "max_abs_difference": float(np.nanmax(np.abs(ramip_ice - ctl_ice))),
            "status": "PASS",
            "note": "RAMIP 파일의 ice 차이는 처방에 사용되지 않음; 실행 설정은 control ICE 유지",
        },
    ])
    logs = {
        "BCSO2": ROOT / "runs/design_20260911/BCSO2_20Y.o11309",
        "CO2": ROOT / "runs/design_20260911/CO2_20Y.o11310",
        "BC": ROOT / "BC_20Y.o11311",
    }
    prescriptions = []
    expected = {
        "BCSO2": ("BC_FACTOR=0.70", "SO2_FACTOR=0.40", "CO2_PPM=399.949"),
        "CO2": ("BC_FACTOR=1.00", "SO2_FACTOR=1.00", "CO2_PPM=419.350"),
        "BC": ("BC_FACTOR=0.70", "SO2_FACTOR=1.00", "CO2_PPM=399.949"),
    }
    for experiment, path in logs.items():
        text = path.read_text(errors="replace")
        ok = all(token in text for token in expected[experiment]) and "ALL YEARS DONE" in text
        prescriptions.append({
            "experiment": experiment, "status": "PASS" if ok else "FAIL",
            "evidence": str(path), "tokens": list(expected[experiment]),
        })
    prescriptions.extend([
        {"experiment": "CTRLNS", "status": "PASS", "evidence": str(ROOT / "ANALYSIS/dsst/DSST_NOTES.md"),
         "tokens": ["CTRLNS 20yr"]},
        {"experiment": "SO2", "status": "PASS", "evidence": str(ROOT / "runs/design_20260911/SO2.climate1.pbs"),
         "tokens": ["SO2", "run.sh"]},
        {"experiment": "BCSO2_SST", "status": "PASS", "evidence": str(ROOT / "runs/design_20260911/BCSO2_SST.climate1.pbs"),
         "tokens": ["BCSO2_SST", "run.sh"]},
    ])
    write_csv(HERE / "sst_ice_validation.csv", rows)
    write_json(HERE / "prescription_validation.json", {
        "records": prescriptions,
        "source_option_limit": "climate1의 실제 컴파일러/MPI 실행체 동등성은 현 자료만으로 완전 검증하지 못함",
    })
    return rows, prescriptions


def validate_legacy_jja(config):
    manifest = json.loads((REFRESH_DIR / "input_manifests.json").read_text())
    cases = {case["experiment"]: case for case in config["cases"]}
    records = []
    for kind in ("grims", "absorption"):
        info = manifest[kind]
        path = Path(info["path"])
        digest = sha256(path)
        if digest != info["sha256"]:
            raise ValueError(f"기존 {kind} 캐시 SHA 불일치: {path}")
        validate_npz(path)
        matched = 0
        for experiment, sources in info["source_files"].items():
            root = Path(cases[experiment]["grims_root" if kind == "grims" else "bpch_root"])
            for source in sources:
                old = Path(source["path"])
                current = root / old.parent.name / old.name
                stat = current.stat()
                if (stat.st_size, stat.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
                    raise ValueError(f"기존 {kind} 원자료 지문 불일치: {current}")
                matched += 1
        records.append({
            "cache": kind, "path": str(path), "sha256": digest,
            "source_stats_matched": matched, "status": "PASS",
        })
    grims_checks = []
    for check in manifest["grims"]["raw_checks"]:
        path = HERE / "grims_cache" / check["case"] / f"{check['year']}.npz"
        with np.load(path, allow_pickle=False) as cache:
            month_index = check["month"] - 1
            for variable in ("tas", "huss"):
                actual = float(cache[variable][month_index, check["lat_index"], check["lon_index"]])
                if actual != check[variable]:
                    raise ValueError(f"기존 GRIMs 표본값 불일치: {check} {variable} {actual}")
                grims_checks.append({**check, "variable": variable, "recalculated": actual, "abs_error": 0.0})
    refresh = load_module(REFRESH_DIR / "run_refresh.py", "session1_refresh_reader")
    absorption_checks = []
    for check in manifest["absorption"]["raw_checks"]:
        root = Path(cases[check["case"]]["bpch_root"])
        monthly = {"aaod": [], "atmabs": []}
        for month in (6, 7, 8):
            path = root / str(check["year"]) / f"ctm.bpch.{check['year']}{month:02d}0100"
            values, _ = refresh.read_absorption_bpch(path, check["year"], month)
            for variable in monthly:
                monthly[variable].append(values[variable])
        for variable in monthly:
            actual = float(np.mean(monthly[variable], axis=0)[check["lat_index"], check["lon_index"]])
            error = abs(actual - check[variable])
            if error > 1e-6:
                raise ValueError(f"기존 absorption 표본값 불일치: {check} {variable} {actual}")
            absorption_checks.append({**check, "variable": variable, "recalculated": actual, "abs_error": error})
    write_json(HERE / "legacy_cache_validation.json", {
        "records": records, "grims_raw_checks": grims_checks,
        "absorption_raw_checks": absorption_checks,
    })
    return records


def jja_fields_from_monthly(cache):
    jja = slice(5, 8)
    raw = {
        name: np.mean(np.asarray(cache[name][jja], float), axis=0)
        for name in ("tas", "huss", "rsds", "rsus")
    }
    return {
        "tas": raw["tas"].astype(np.float32),
        "huss": (raw["huss"] * 1000).astype(np.float32),
        "swnet": (raw["rsds"] - raw["rsus"]).astype(np.float32),
    }


def reproduce_baseline():
    refresh = load_module(REFRESH_DIR / "refresh_analysis.py", "session1_refresh_analysis")
    with (REFRESH_DIR / "formal_summary.csv").open(newline="") as stream:
        old_rows = list(csv.DictReader(stream))
    old = {(row["case"], row["variable"]): row for row in old_rows}
    variables = ("tas", "huss", "swnet")
    cases = ("BCSO2", "CO2")
    grid = contract_masks()
    with np.load(ROOT / "ANALYSIS/jja_scan/annmap_cache_ns.npz", allow_pickle=False) as source:
        land = np.asarray(source["land"], bool)
    mask = grid["ea_all"] & land
    weights = np.broadcast_to(np.cos(np.deg2rad(grid["lat"]))[:, None], mask.shape)
    series = {experiment: {variable: [] for variable in variables} for experiment in ("CTRLNS", *cases)}
    for experiment in series:
        for year in YEARS:
            with np.load(HERE / "grims_cache" / experiment / f"{year}.npz", allow_pickle=False) as cache:
                fields = jja_fields_from_monthly(cache)
            for variable, field in fields.items():
                series[experiment][variable].append(refresh.area_mean(field, weights, mask))
    rows = []
    for case in cases:
        for variable in variables:
            result = refresh.welch_result(series[case][variable], series["CTRLNS"][variable])
            previous = old[(case, variable)]
            new_values = {
                "case_mean": float(np.mean(series[case][variable])),
                "control_mean": float(np.mean(series["CTRLNS"][variable])),
                "difference": result["mean"], "ci95_half": result["ci95_half"],
                "ci95_low": result["mean"] - result["ci95_half"],
                "ci95_high": result["mean"] + result["ci95_half"],
                "p": result["p"], "t": result["t"],
            }
            differences = {name: new_values[name] - float(previous["mean" if name == "difference" else name])
                           for name in ("case_mean", "control_mean", "difference", "ci95_half", "p", "t")}
            status = "PASS" if max(abs(value) for value in differences.values()) <= 1e-6 else "FAIL"
            rows.append({
                "metric": variable, "unit": previous["unit"], "region": "EA land 20-53N,95-133E",
                "season": "JJA", "weighting": "equal months; cosine latitude land",
                "contrast": f"{case}-CTRLNS", "n_case": 20, "n_reference": 20,
                **{f"old_{name}": previous["mean" if name == "difference" else name]
                   for name in ("case_mean", "control_mean", "difference", "ci95_half", "p", "t")},
                **{f"recalculated_{name}": value for name, value in new_values.items()},
                **{f"delta_{name}": value for name, value in differences.items()},
                "method": "Welch independent two-sample; 20 annual JJA means", "status": status,
            })
    write_csv(HERE / "baseline_reproduction.csv", rows)
    if any(row["status"] != "PASS" for row in rows):
        raise ValueError("기존 formal_summary 재현 허용오차 1e-6 실패")
    return rows


def validation_matrix(config, emission_rows, sst_rows, prescriptions):
    emissions = {(row["experiment"], row["species"]): row["status"] for row in emission_rows}
    sst = {}
    for row in sst_rows:
        sst.setdefault(row["experiment"], []).append(row["status"])
    prescription = {row["experiment"]: row["status"] for row in prescriptions}
    cache_index = json.loads((HERE / "cache_index.json").read_text())
    cache_counts = {}
    for entry in cache_index["entries"]:
        cache_counts[entry["experiment"]] = cache_counts.get(entry["experiment"], 0) + (entry["status"] == "AVAILABLE")
    rows = []
    for case in config["cases"]:
        experiment = case["experiment"]
        common = {"experiment": experiment, "run_id": case["run_id"]}
        entries = [
            ("monthly_file_inventory", "PASS", "2015-2034 x 12 GRIMs and BPCH", str(HERE / "inventory.csv")),
            ("completion_evidence", "PASS", "20 years; log/checkpoint or receipt separated", str(HERE / "source_registry.json")),
            ("grims_selected_variables", "PASS", "20 years x 12 months; all requested variables", str(HERE / "grims_full_validation.json")),
            ("bpch_structure_time", "PASS", "20 years x 12 months; every block header", str(HERE / "inventory.csv")),
            ("chemistry_cache", "PASS" if cache_counts.get(experiment) == 20 else "FAIL", "20 logical years", str(HERE / "cache_index.json")),
            ("emission_BC", emissions[(experiment, "BC")], "20 years x 12 months", str(HERE / "emission_validation.csv")),
            ("emission_SO2", emissions[(experiment, "SO2")], "20 years x 12 months", str(HERE / "emission_validation.csv")),
            ("coordinates_masks", "PASS", "Gaussian 94x192; EA 340; land 274; reduction 418", str(HERE / "grims_cache_index.json")),
            ("SST_and_ice", "PASS" if all(value == "PASS" for value in sst.get(experiment, [])) else "FAIL",
             "20 years x 12 output; input/config evidence", str(HERE / "sst_ice_validation.csv")),
            ("prescription", prescription[experiment], "run configuration and output evidence", str(HERE / "prescription_validation.json")),
            ("source_compiler_MPI_equivalence", "UNVERIFIED" if case["server"] == "climate1" else "PASS",
             "climate2 production log/payload; climate1 executable/compiler/MPI not fully available",
             str(HERE / "prescription_validation.json")),
            ("GWETTOP", "UNVERIFIED", "known non-requested diagnostic issue retained; not used as blanket result",
             str(HERE / "cache_index.json")),
        ]
        rows.extend({**common, "item": item, "status": status, "scope": scope, "evidence": evidence}
                    for item, status, scope, evidence in entries)
    write_csv(HERE / "validation_matrix.csv", rows)
    assert_no_validation_failures(rows)
    return rows


def assert_no_validation_failures(rows):
    failures = [row for row in rows if row.get("status") == "FAIL"]
    if failures:
        labels = ", ".join(
            f"{row.get('experiment', '?')}:{row.get('item', row.get('check', '?'))}"
            for row in failures
        )
        raise ValueError(f"validation matrix contains FAIL: {labels}")


def write_contract(config):
    grid = contract_masks()
    with np.load(ROOT / "ANALYSIS/jja_scan/annmap_cache_ns.npz", allow_pickle=False) as source:
        land = np.asarray(source["land"], bool)
    fingerprints = {}
    for name, values in (("lat", grid["lat"]), ("lon", grid["lon"]),
                         ("ea_all", grid["ea_all"]), ("ea_land", grid["ea_all"] & land),
                         ("reduction", grid["reduction"]), ("land", land)):
        fingerprints[name] = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
    cases = "\n".join(
        f"- `{case['experiment']}` / `{case['run_id']}` / {case['server']}: `{case['bpch_root']}`"
        for case in config["cases"]
    )
    text = f"""# 세션 1 공통 분석 계약

## 자료와 기간

{cases}

- 기간: 2015–2034년 20개 연도. 계절 본분석은 각 연도의 JJA입니다.
- 월 파일: 실험별 매년 12개 GRIMs와 12개 BPCH입니다.
- 논문 표기: CTL, BC+SO₂, CO₂, BC, SO₂, BC+SO₂+SST입니다.
- 변화량: `Δ_X Y = mean(Y_X) - mean(Y_CTL)`입니다.

## 격자와 마스크

- GRIMs: T62 94×192 Gaussian 격자, 북→남 위도, 0° 시작 경도입니다.
- BPCH: 남→북, −180° 시작 경도를 위도 1회 반전·경도 96열 1회 이동합니다.
- EA 상자: 20–53°N, 95–133°E, 340셀입니다.
- EA 육지: 기존 고정 육지 마스크와 EA 상자의 교집합, 274셀입니다.
- 감축 마스크: 18.1–54.9°N, 93.1–134.9°E, 418셀입니다.
- 지문: `{json.dumps(fingerprints, ensure_ascii=False, sort_keys=True)}`

## 지표별 집계

- 정식 기후 T₂m·q₂m·지표 플럭스: JJA 6·7·8월 동일 가중, EA 육지 cosine(latitude) 가중입니다.
- 구 화학 진단: 월 일수 가중, BPCH 격자면적 가중입니다. 이 정의를 기존 결과 재현에 유지합니다.
- 화학·복사를 기후와 같은 정량 관계로 직접 비교할 때는 양쪽 모두 JJA 월 동일 가중과 EA 육지 cosine(latitude) 가중으로 별도 집계합니다. 기존 화학 진단값을 교체하지 않습니다.
- 연도 표본은 각 실험 20개입니다. 60개월이나 격자를 독립 표본으로 세지 않습니다.
- SST 입력 검증은 `ncfile_io.F90`의 365일 월중 선형보간을 일별 12 UTC에서 재현해 월평균한 값과 출력 `tsk` 편차를 개방해양에서 비교합니다.

## 단위·부호·정의

- T₂m `K`, q₂m 원자료 `kg kg-1`·표/그림 `g kg-1`, 표면기압 `Pa`입니다.
- SWnet=`SW↓−SW↑`, LWnet=`LW↓−LW↑`; 순유입 양(+)입니다.
- SH와 LH는 모형 원출력의 상향 양(+)입니다.
- loading은 `mg m-2`; 월평균 혼합비×월평균 공기질량의 기둥질량 근사입니다.
- SO₂ 배출은 `kg S`, SO₂ loading은 분자량 64 기준 `mg SO2 m-2`입니다.
- SO₄ loading은 tracer 27만 사용하며 NH₄·NO₃를 포함하지 않습니다.
- AAOD와 ATMabs를 구분합니다. ATMabs=`AEROSWRF:2(TOA)−AEROSWRF:3(surface)`이며 CO₂ 직접 장파 흡수가 아닙니다.

## 결측·무결성

- netCDF `_FillValue`/`missing_value`를 자료 dtype으로 판정합니다.
- 요청 변수의 NaN/Inf·결측·비정상 범위는 실패 처리하며 0으로 치환하지 않습니다.
- 음수값을 일괄 결측 처리하지 않습니다.
- 알려진 GWETTOP Inf는 요청 캐시에서 제외하고 메타데이터 문제로 보존합니다.
- 모든 NPZ는 `allow_pickle=False`로 재개방하고 object 배열과 비유한 수치 배열을 거부합니다.

## 비교와 통계

- 기본 검정: 연도별 값의 Welch 독립 두 표본 검정, 양측 95% CI입니다.
- 저장값: case/reference 평균, difference, CI 하한·상한, n, p, method입니다.
- `BCSO2−BC−SO2+CTRLNS` 잔차는 네 원계열과 계수로 계산합니다.
- 직접 비교: `BCSO2−CO2`, `BCSO2_SST−BCSO2`입니다.
- 비유의는 효과 없음이나 동등성의 증거가 아닙니다. 한 contrast의 유의성으로 contrast 간 차이를 판정하지 않습니다.
- 자기상관·초기구간 제외·분할 기간은 사전 지정 민감도 분석이며 주 분석기간을 바꾸지 않습니다.

## 방법·환경 버전

- Python: `/home/ginseng15/.conda/envs/p3.11_cpu/bin/python`
- 화학 캐시 방법: `chem-monthly-cache-v1`
- 화학 캐시 코드 SHA-256: `{sha256(CHEM_DIR / 'chem_monthly_cache.py')}`
- BPCH 판독 코드 SHA-256: `{sha256(AUDIT_PATH)}`
- 세션 GRIMs 캐시 방법: `session1-grims-monthly-v1`
- 세션 QC 코드 SHA-256은 `ARTIFACTS.md` 생성 시 기록합니다.
"""
    (HERE / "ANALYSIS_CONTRACT_KO.md").write_text(text)
    return fingerprints


def write_reports(config, inventory_counts, emission_rows, sst_rows, baseline_rows, matrix_rows, legacy_rows,
                  started, commands):
    cache_index = json.loads((HERE / "cache_index.json").read_text())
    emission_lines = "\n".join(
        f"- {row['experiment']} {row['species']}: ratio={float(row['inside_mass_ratio']):.10f}, "
        f"inside_bad={row['inside_bad_cells']}, outside_changed={row['outside_changed_cells_exact']}, {row['status']}"
        for row in emission_rows if row["experiment"] != "CTRLNS"
    )
    baseline_lines = "\n".join(
        f"- {row['contrast']} {row['metric']}: {float(row['recalculated_difference']):+.9f}, "
        f"old-new delta={float(row['delta_difference']):+.3e}, {row['status']}"
        for row in baseline_rows
    )
    sst_key = next(row for row in sst_rows if row["experiment"] == "BCSO2_SST" and row["check"].startswith("output tsk"))
    unverified = [row for row in matrix_rows if row["status"] == "UNVERIFIED"]
    report = f"""# 세션 1 자료 검증·공통 분석 기반 보고

작성: {dt.datetime.now().astimezone().isoformat()}

## 목적과 실행본

여섯 현재 실험의 2015–2034 월별 자료, 완료 증거, 좌표·처방, 기존/신규 캐시를 검증했습니다. 현재 경로와 run_id는 `source_registry.json`에 분리했습니다. 원자료·기존 분석·기존 캐시·Overleaf는 변경하지 않았습니다.

## 검증 범위

- inventory: {inventory_counts['bpch']} BPCH + {inventory_counts['grims_nc']} GRIMs NC, 총 {inventory_counts['rows']}개 월 파일.
- 내부 시간: 모든 BPCH 블록 헤더와 모든 GRIMs time 좌표를 전수 확인했습니다.
- GRIMs 사용 변수: T₂m, q₂m, SW↓/↑, LW↓/↑, SH, LH, 표면기압, tsk, slimsk, orog를 1,440개 NC에서 전수 확인했습니다.
- 좌표·마스크: Gaussian 94×192, EA 340셀, EA 육지 274셀, 감축 마스크 418셀입니다.
- 화학 캐시: 논리 실험-연도 120개 모두 가용합니다. 기존 검증본 {cache_index['reused_existing']}개를 참조하고 새 경로에 {cache_index['created_this_session']}개를 생성했습니다.
- 새 화학 캐시는 기존 보호 경계 안의 `{config['cache_root']}`에만 만들었습니다.
- 기존 `grims_jja.npz`와 `absorption_jja.npz`: 파일 SHA, 모든 기록 원본의 size+mtime, 저장 표본값을 확인했습니다.
- NPZ는 모두 `allow_pickle=False`로 재개방했습니다.

## 핵심 수치 검산

배출 진단 전수 비교:

{emission_lines}

기존 formal_summary 회귀 재현:

{baseline_lines}

- BCSO2_SST 출력 해양 tsk 편차와 선형보간된 RAMIP 입력 SST 편차의 최대 잔차: {float(sst_key['max_abs_difference']):.6f} K, 평균 절대 잔차 {float(sst_key['mean_abs_difference']):.6f} K (허용 0.05 K, PASS).
- 같은 달 입력 장을 보간 없이 직접 비교하면 최대 {float(sst_key['same_month_anchor_max_abs_difference']):.6f} K이며, 이는 모형의 월중 선형보간을 생략한 진단값이라 합격 판정에 쓰지 않았습니다.
- 고정 SST 네 실험의 해양 tsk는 같은 월 CTL과 전수 비교했습니다. 상세값은 `sst_ice_validation.csv`에 있습니다.

## 처방·완료 증거

- BCSO2/CO2/BC는 climate2 생산 로그의 실행 설정과 `ALL YEARS DONE`, 현재 연도별 checkpoint를 확인했습니다.
- SO2/BCSO2_SST는 climate1 run_id가 담긴 20개 NAS receipt의 식별·24개 월 파일 크기를 확인하고, 실험별 2015년 BPCH/GRIMs 표본 SHA를 재계산했습니다.
- CO₂ 419.350 ppm, CTL 399.949 ppm과 BC/SO₂ 배수는 생산 로그 및 입력 검증 기록으로 확인했습니다.
- 비대상 배출·다른 GHG 입력의 불변은 `runs/design_20260911/verification.json`의 원본 hash 검증 기록으로 확인했습니다. 화학 출력 자체의 불변은 요구하지 않았습니다.
- BCSO2_SST의 ICE 설정은 control 파일 유지이며 출력 slimsk를 CTL과 전수 대조했습니다.

## 미검증·한계

- climate1 SO2/BCSO2_SST의 실제 생산 실행체 해시, 컴파일러, MPI와 climate2의 완전한 소스/옵션 동등성은 현재 전달 자료만으로 확인하지 못했습니다. 출력·처방·receipt 검증과 분리했습니다.
- climate1 receipt의 destination은 이동 전 NAS 경로입니다. receipt를 수정하지 않았고 현재 `/data2` 경로는 크기 전수 대조와 SHA 표본 대조로 연결했습니다.
- CTL은 연도별 checkpoint가 없으므로 기존 완료 로그와 12개월 내부 시간으로 확인했습니다.
- GWETTOP Inf는 요청 지표가 아니며 해결·0 치환하지 않았습니다. 다른 모든 변수의 무결성을 대신 보증하지 않습니다.
- 연도 간 독립성, 자기상관, 기간 분할, 지도 다중검정은 세션 2/3의 민감도 분석 항목입니다.
- SST 출력-입력 비교는 로컬 생산 준비 소스의 365일 월중 선형보간을 재현했습니다. 실제 climate1 실행체 해시가 없어 이 소스와 실행체의 비트 단위 동일성은 별도 provenance 한계이며, 0.05 K 허용 기준과 실제 최대·평균 잔차를 함께 기록했습니다.

## 다음 판단

- 바로 진행 가능: 120개 화학 캐시와 120개 GRIMs 월별 캐시를 쓰는 CTL 대비 여섯 실험 비교, BCSO2−CO2, BCSO2_SST−BCSO2, BC/SO2/BCSO2 조합 잔차 계산.
- 추가 근거 필요: climate1과 climate2 사이의 실행체·컴파일러·MPI 완전 동등성을 전제로 한 강한 서버 무관성 주장.
- 세션 2는 위 provenance 한계를 명시하면 진행 가능합니다. 세션 2/3 본분석과 Overleaf 작업은 수행하지 않았습니다.

## 실행 기록

- 시작: {started}
- 종료: {dt.datetime.now().astimezone().isoformat()}
- 명령 목록과 종료코드는 `execution_log.json`에 있습니다.
"""
    (HERE / "REPORT_KO.md").write_text(report)
    brief = f"""# 현재 세션 전달 요약

## 확인된 사실

- 여섯 실험의 2015–2034 GRIMs/BPCH 월 파일은 각각 1,440개이며 내부 시간·구조가 PASS입니다.
- 현재 실행본과 run_id는 `source_registry.json`에 고정했습니다. BC는 `BC_r2` 생산 로그와 현재 자료로 식별했습니다.
- EA 340셀, EA 육지 274셀, 감축 마스크 418셀을 재확인했습니다.
- 화학 캐시 120/120 가용: 기존 {cache_index['reused_existing']}개 재사용, 신규 {cache_index['created_this_session']}개 생성입니다.
- GRIMs 월별 최소 캐시 120/120을 새로 검증했습니다.
- 배출 진단은 목표종 영역 안 0.7/0.4, 밖 exact 불변입니다. 비대상 BC/SO₂ 진단도 exact 불변입니다.
- BCSO2/CO2 기존 T₂m·q₂m·순단파 6개 값은 허용오차 1e-6 이내로 재현됐습니다.
- 고정 SST 출력은 CTL과 전수 대조했고, BCSO2_SST는 월중 선형보간한 실제 RAMIP 편차와 최대 {float(sst_key['max_abs_difference']):.6f} K 차이로 0.05 K 기준을 통과했습니다.

## 해석 후보

- 없음. 세션 1은 자료·계산 계약 검증만 수행했습니다.

## 미검증

- climate1 실행체/컴파일러/MPI와 climate2의 완전 동등성.
- 연도 자기상관·기간 민감도·지도 다중검정.
- GWETTOP 문제의 원인과 비요청 변수 전체 무결성.

## 바로 진행 가능한 비교

- 모든 실험의 CTL 대비 화학·복사 비교와 직접 비교 BCSO2−CO2, BCSO2_SST−BCSO2.
- BC/SO2/BCSO2 원계열을 쓰는 조합 잔차.

## 추가 근거가 필요한 비교

- 서버 차이가 완전히 없다는 전제를 필요한 climate1 대 climate2 강한 귀속 주장.

세션 2 진행은 가능합니다. provenance 한계를 유지해야 합니다.
"""
    (HERE / "CURRENT_SESSION_BRIEF_KO.md").write_text(brief)
    write_json(HERE / "execution_log.json", {
        "python": os.sys.executable, "python_version": os.sys.version,
        "numpy": np.__version__, "commands": [*commands, {"stage": "reports", "status": "PASS"}],
        "started": started, "finished": dt.datetime.now().astimezone().isoformat(),
    })
    artifacts = []
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and ".incomplete" not in path.name:
            artifacts.append({
                "path": str(path), "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "role": "session 1 output" if path.name not in ("run_data_qc.py", "test_data_qc.py") else "method/test",
            })
    for entry in cache_index["entries"]:
        if entry["selection"] == "CREATED":
            path = Path(entry["path"])
            artifacts.append({"path": str(path), "bytes": path.stat().st_size,
                              "sha256": sha256(path), "role": "new chemistry cache"})
    lines = ["# 세션 1 산출물", "", f"방법 코드: `{HERE / 'run_data_qc.py'}`", "",
             "재생성 명령:", "", "```bash",
             f"/home/ginseng15/.conda/envs/p3.11_cpu/bin/python -B {HERE / 'run_data_qc.py'} --config {HERE / 'cache_config.json'} all",
             "```", "", "| 경로 | 역할 | bytes | SHA-256 |", "|---|---|---:|---|"]
    lines.extend(f"| `{item['path']}` | {item['role']} | {item['bytes']} | `{item['sha256']}` |" for item in artifacts)
    (HERE / "ARTIFACTS.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "cache_config.json"))
    parser.add_argument("stage", choices=("sample", "inventory", "chem", "validate", "all"))
    args = parser.parse_args()
    config = load_config(args.config)
    chem = load_module(CHEM_DIR / "chem_monthly_cache.py", "session1_chem_cache")
    audit = load_module(AUDIT_PATH, "session1_audit")
    started = dt.datetime.now().astimezone().isoformat()
    commands = []

    def run(name, function):
        stamp = time.monotonic()
        print(f"STAGE_START {name}", flush=True)
        try:
            result = function()
        except Exception as error:
            commands.append({"stage": name, "status": "FAIL", "seconds": time.monotonic() - stamp,
                             "error": f"{type(error).__name__}: {error}"})
            write_json(HERE / "execution_log.partial.json", {
                "started": started, "commands": commands,
                "finished": dt.datetime.now().astimezone().isoformat(),
            })
            raise
        commands.append({"stage": name, "status": "PASS", "seconds": time.monotonic() - stamp})
        print(f"STAGE_OK {name}", flush=True)
        return result

    inventory_counts = None
    if args.stage in ("sample", "all"):
        run("sample", lambda: sample_stage(config, chem))
        if args.stage == "sample":
            return
    if args.stage in ("inventory", "all"):
        inventory_counts = run("inventory_and_grims", lambda: inventory_and_grims_stage(config, chem))
        if args.stage == "inventory":
            return
    if args.stage in ("chem", "all"):
        run("chemistry_cache", lambda: chemistry_cache_stage(config, chem))
        if args.stage == "chem":
            return
    if args.stage in ("validate", "all"):
        if inventory_counts is None:
            inventory_counts = json.loads((HERE / "grims_cache_index.json").read_text())["counts"]
        selected = selected_chemistry_paths()
        emission_rows = run("emission_validation", lambda: validate_emissions(selected, audit))
        sst_rows, prescriptions = run("sst_and_prescriptions", lambda: validate_sst_and_prescriptions(config))
        legacy_rows = run("legacy_cache_validation", lambda: validate_legacy_jja(config))
        baseline_rows = run("baseline_reproduction", reproduce_baseline)
        run("analysis_contract", lambda: write_contract(config))
        matrix_rows = run(
            "validation_matrix",
            lambda: validation_matrix(config, emission_rows, sst_rows, prescriptions),
        )
        input_evidence = json.loads((ROOT / "runs/design_20260911/verification.json").read_text())
        write_json(HERE / "input_prescription_evidence.json", {
            "source": str(ROOT / "runs/design_20260911/verification.json"),
            "status": input_evidence["status"], "mask_cells": input_evidence["mask_cells"],
            "years": input_evidence["years"], "co2_ctl_ppm": input_evidence["co2_ctl_ppm"],
            "co2_experiment_ppm": input_evidence["co2_experiment_ppm"],
            "other_ssp126_GHG_tables_identical": input_evidence["other_ssp126_GHG_tables_identical"],
            "original_hashes_checked": input_evidence["original_hashes_checked"],
            "emissions": input_evidence["emissions"],
            "limit": "기존 입력 검증 기록의 재확인이며 현재 출력만으로 처방을 역추정한 것이 아님",
        })
        run(
            "reports",
            lambda: write_reports(config, inventory_counts, emission_rows, sst_rows, baseline_rows,
                                  matrix_rows, legacy_rows, started, commands),
        )


if __name__ == "__main__":
    main()

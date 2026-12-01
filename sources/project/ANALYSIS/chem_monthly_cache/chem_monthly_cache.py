#!/usr/bin/env python3
"""완료된 GRIMs BPCH 연도의 월별 2-D 화학 캐시를 만듭니다."""
import importlib.util
import argparse
import calendar
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = Path(__file__).resolve().parent
AUDIT_PATH = ROOT / "handoffs/climate1_output_audit_2015_20260911/audit_outputs.py"

AOD = {
    "aod550_so4": ("OD-MAP-$", 6),
    "aod550_bc": ("OD-MAP-$", 9),
    "aod550_oc": ("OD-MAP-$", 12),
    "aod550_seasalt_accum": ("OD-MAP-$", 15),
    "aod550_seasalt_coarse": ("OD-MAP-$", 18),
    "aod550_dust": ("OD-MAP-$", 4),
}
MAP_KEYS = ("loading_bc_mg_m2", "loading_so2_mg_m2", "loading_so4_mg_m2",
            "emission_bc_anth_kg", "emission_so2_anth_kg_s", *AOD, "aod550_total")
REQUIRED_CACHE_KEYS = set(MAP_KEYS) | {"year", "months", "month_days", "time_start", "time_end",
                                       "lat", "lon", "grid_area_m2", "east_asia_reduction_mask",
                                       "metadata_json"}
CHECKPOINT_FILES = {"sigit", "sigitdt", "sfci", "sig_restart", "nco_restart",
                    "lsm_restart", "chemi", "cspeci", "megani"}


def _load_audit():
    spec = importlib.util.spec_from_file_location("grims_output_audit", AUDIT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = _load_audit()
METHOD_VERSION = "chem-monthly-cache-v1"
AUDIT.KEEP |= set(AOD.values())


def grid():
    lat, lon, _, mask = AUDIT.grid()
    return lat, lon, mask


def extract_month(blocks):
    """필요한 3-D 진단만 2-D 월별 지도로 줄이고 netCDF 격자로 맞춥니다."""
    loads, area = AUDIT.loading(blocks)
    maps = {
        "loading_bc_mg_m2": AUDIT.to_nc_grid(loads["BC"]),
        "loading_so2_mg_m2": AUDIT.to_nc_grid(loads["SO2"]),
        "loading_so4_mg_m2": AUDIT.to_nc_grid(loads["SO4"]),
        "emission_bc_anth_kg": AUDIT.to_nc_grid(blocks[("BC-ANTH", 34)].sum(axis=0)),
        "emission_so2_anth_kg_s": AUDIT.to_nc_grid(blocks[("SO2-AN-$", 26)].sum(axis=0)),
        "grid_area_m2": AUDIT.to_nc_grid(area),
    }
    for name, key in AOD.items():
        maps[name] = AUDIT.to_nc_grid(blocks[key].sum(axis=0))
    maps["aod550_total"] = sum(maps[name] for name in AOD)
    for name, values in maps.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{name}에 NaN/Inf가 있습니다.")
    return maps


def _year_months(folder, pattern, month_slice):
    months = []
    for path in folder.glob(pattern):
        try:
            month = int(path.name[month_slice])
        except ValueError:
            continue
        if 1 <= month <= 12:
            months.append(month)
    return sorted(months)


def _log_complete(folder, year):
    needles = ("restart file written", f"DATE: {year + 1}/01/01", "CLEANUP: deallocating arrays now")
    for path in folder.glob("fcstout.ft*"):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 512 * 1024))
            text = stream.read().decode(errors="replace")
        if all(needle in text for needle in needles):
            return True
    return False


def _checkpoint_complete(folder, verify_hashes):
    path = folder / "CHECKPOINT.sha256"
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return False
    entries = {}
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  ([^/]+)", line)
        if not match or match[2] in entries:
            return False
        source = folder / match[2]
        if not source.is_file():
            return False
        entries[match[2]] = (match[1], source)
    return set(entries) == CHECKPOINT_FILES and (not verify_hashes or all(
        AUDIT.sha256(source) == digest for digest, source in entries.values()
    ))


def _receipt_complete(folder, year, case):
    path = folder / "NAS_RECEIPT.json"
    try:
        receipt = json.loads(path.read_text())
        if (receipt.get("year") != year or receipt.get("case") != case.get("experiment")
                or receipt.get("run_id") != case.get("run_id")
                or Path(receipt.get("destination", "")).resolve() != folder.resolve()
                or not isinstance(receipt.get("files"), dict)):
            return False
        files = receipt["files"]
        names = [f"ctm.bpch.{year}{month:02d}0100" for month in range(1, 13)]
        names += [f"grims.{year}{month:02d}.monthly.nc" for month in range(1, 13)]
        for name in names:
            entry = files.get(name)
            if (not isinstance(entry, dict) or type(entry.get("bytes")) is not int
                    or re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")) is None
                    or not (folder / name).is_file() or (folder / name).stat().st_size != entry["bytes"]):
                return False
        return True
    except (OSError, TypeError, ValueError, KeyError):
        return False


def completion_status(case, year, verify_hashes=False):
    bpch_root = case.get("bpch_root")
    grims_root = case.get("grims_root")
    completion_root = case.get("completion_root")
    if not bpch_root or not grims_root or not completion_root:
        return {"complete": False, "reasons": [case.get("unavailable_reason", "원자료 경로 없음")], "path": None}
    bpch_folder = Path(bpch_root) / str(year)
    grims_folder = Path(grims_root) / str(year)
    folder = Path(completion_root) / str(year)
    reasons = []
    if not bpch_folder.is_dir() or not grims_folder.is_dir() or not folder.is_dir():
        return {"complete": False, "reasons": ["연도 폴더 없음"], "path": str(folder)}
    roots = (bpch_folder, grims_folder, folder)
    if any("incomplete" in part.lower() for root in roots for part in root.parts) or any(
        "incomplete" in path.name.lower() for root in roots for path in root.iterdir()
    ):
        reasons.append(".incomplete 경로/항목")
    bpch = _year_months(bpch_folder, f"ctm.bpch.{year}??0100", slice(13, 15))
    grims = _year_months(grims_folder, f"grims.{year}??.monthly.nc", slice(10, 12))
    if bpch != list(range(1, 13)):
        reasons.append("BPCH 월 누락/중복")
    if grims != list(range(1, 13)):
        reasons.append("GRIMs 월 누락/중복")
    checks = {
        "log": (_log_complete(folder, year), "완료 로그"),
        "checkpoint": (_checkpoint_complete(folder, verify_hashes), "CHECKPOINT.sha256"),
        "nas_receipt": (_receipt_complete(folder, year, case), "NAS_RECEIPT.json"),
    }
    evidence_list = case.get("completion_evidence", [])
    if not evidence_list:
        reasons.append("완료 증거 설정 없음")
    for evidence in evidence_list:
        if evidence not in checks:
            reasons.append(f"알 수 없는 완료 증거: {evidence}")
        elif not checks[evidence][0]:
            reasons.append(checks[evidence][1])
    return {"complete": not reasons, "reasons": reasons, "path": str(folder)}


def _source_entry(info, path):
    stat = Path(path).stat()
    return {"path": str(Path(path).resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": info["sha256"]}


def _case_identity(case):
    keys = ("server", "experiment", "run_id", "kind", "bpch_root", "grims_root",
            "completion_root", "completion_evidence")
    return {key: case.get(key) for key in keys}


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def _cache_directory(cache_root, case):
    parts = [case.get(key, "") for key in ("server", "experiment", "run_id")]
    if any(re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None for part in parts):
        raise ValueError("server/experiment/run_id가 안전한 경로 이름이 아닙니다.")
    return Path(cache_root).resolve().joinpath(*parts)


def _source_paths(case, year):
    bpch = Path(case["bpch_root"]) / str(year)
    grims = Path(case["grims_root"]) / str(year)
    return (
        [bpch / f"ctm.bpch.{year}{month:02d}0100" for month in range(1, 13)],
        [grims / f"grims.{year}{month:02d}.monthly.nc" for month in range(1, 13)],
    )


def _same_source_stats(metadata, bpch_paths, grims_paths):
    for group, paths in (("bpch", bpch_paths), ("grims", grims_paths)):
        old = metadata.get("sources", {}).get(group, [])
        if len(old) != 12:
            return False
        for saved, path in zip(old, paths):
            try:
                stat = path.stat()
            except OSError:
                return False
            if (saved.get("path"), saved.get("bytes"), saved.get("mtime_ns")) != (
                str(path.resolve()), stat.st_size, stat.st_mtime_ns
            ):
                return False
    return True


def _find_fast_skip(destination, year, case_identity, code_sha, audit_sha, bpch_paths, grims_paths):
    paths = sorted(destination.glob(f"{year}.npz")) + sorted(destination.glob(f"{year}__*.npz"))
    for path in paths:
        metadata = _read_valid_cache(path, required_keys=REQUIRED_CACHE_KEYS)
        if (metadata and metadata.get("method_version") == METHOD_VERSION
                and metadata.get("code_sha256") == code_sha
                and metadata.get("audit_code_sha256") == audit_sha
                and metadata.get("case") == case_identity
                and _same_source_stats(metadata, bpch_paths, grims_paths)):
            return {"status": "SKIP_VALIDATED", "path": path}
    return None


def _direct_sample_checks(blocks, maps):
    points = ((0, 0), (26, 62), (47, 96), (93, 191))
    checks = []
    sources = {
        "emission_bc_anth_kg": lambda j, i: blocks[("BC-ANTH", 34)][:, j, i].sum(),
        "emission_so2_anth_kg_s": lambda j, i: blocks[("SO2-AN-$", 26)][:, j, i].sum(),
    }
    for name, key in AOD.items():
        sources[name] = lambda j, i, key=key: blocks[key][:, j, i].sum()
    air = blocks[("BXHGHT-$", 2)]; area = blocks[("DXYP", 1)][0]
    for name, components in AUDIT.SPECIES.items():
        sources[f"loading_{name.lower()}_mg_m2"] = lambda j, i, components=components: sum(
            (blocks[("IJ-AVG-$", tracer)][:, j, i] * air[:, j, i] * (mw / 28.97)).sum()
            for tracer, mw in components
        ) / area[j, i] * 1e6
    for row, column in points:
        raw_row, raw_column = 93 - row, (column - 96) % 192
        for name, source in sources.items():
            expected = float(source(raw_row, raw_column)); actual = float(maps[name][row, column])
            checks.append({"variable": name, "lat_index": row, "lon_index": column,
                           "raw_lat_index": raw_row, "raw_lon_index": raw_column,
                           "source": expected, "cache": actual, "abs_error": abs(actual - expected)})
    return checks


def _alignment(blocks, grims):
    result = {}
    for key, name, factor in ((('DAO-FLDS', 19), "tsk", 1.0),
                              (('DAO-FLDS', 5), "tas", 1.0),
                              (('PEDGE-$', 1), "sp", 100.0)):
        if key not in blocks or name not in grims:
            result[name] = {"status": "UNAVAILABLE"}
            continue
        chem = AUDIT.to_nc_grid(blocks[key][0] * factor); model = grims[name]
        if not np.isfinite(chem).all() or not np.isfinite(model).all():
            result[name] = {"status": "FAIL", "reason": "NaN/Inf 또는 결측"}
            continue
        rmse = float(np.sqrt(np.mean((chem - model) ** 2)))
        flipped = float(np.sqrt(np.mean((chem[::-1] - model) ** 2)))
        shifted = float(np.sqrt(np.mean((np.roll(chem, 96, axis=1) - model) ** 2)))
        result[name] = {"status": "PASS" if rmse < min(flipped, shifted) else "FAIL",
                        "rmse": rmse, "NS_flipped_rmse": flipped, "lon180_shift_rmse": shifted}
    return result


def _issues(info):
    return {name: stats for name, stats in info.get("variables", {}).items()
            if stats.get("nan") or stats.get("inf") or stats.get("huge_unmasked")}


def _verify_receipt_hashes(case, year, sources):
    if "nas_receipt" not in case.get("completion_evidence", []):
        return
    path = Path(case["completion_root"]) / str(year) / "NAS_RECEIPT.json"
    receipt = json.loads(path.read_text())
    for group in ("bpch", "grims"):
        for source in sources[group]:
            expected = receipt["files"][Path(source["path"]).name]["sha256"]
            if source["sha256"] != expected:
                raise ValueError(f"NAS receipt SHA-256 불일치: {source['path']}")


def build_year(case, year, cache_root, bpch_reader=None, grims_reader=None):
    status = completion_status(case, year, verify_hashes=True)
    if not status["complete"]:
        raise ValueError("완료 연도가 아닙니다: " + ", ".join(status["reasons"]))
    bpch_reader = bpch_reader or AUDIT.read_bpch
    grims_reader = grims_reader or AUDIT.read_grims
    bpch_paths, grims_paths = _source_paths(case, year)
    destination = _cache_directory(cache_root, case)
    code_sha = AUDIT.sha256(Path(__file__))
    audit_sha = AUDIT.sha256(AUDIT_PATH)
    case_identity = _case_identity(case)
    if destination.is_dir():
        skipped = _find_fast_skip(destination, year, case_identity, code_sha, audit_sha, bpch_paths, grims_paths)
        if skipped:
            return skipped
    monthly = {}; bpch_sources = []; grims_sources = []; alignments = {}; issues = {}; sample_checks = []
    area = None
    for month, bpch_path, grims_path in zip(range(1, 13), bpch_paths, grims_paths):
        blocks, bpch_info = bpch_reader(bpch_path, year, month)
        grims, grims_info = grims_reader(grims_path, year, month)
        maps = extract_month(blocks)
        if area is None:
            area = maps.pop("grid_area_m2")
        elif not np.array_equal(area, maps.pop("grid_area_m2")):
            raise ValueError("월별 격자 면적이 다릅니다.")
        for name, values in maps.items():
            monthly.setdefault(name, []).append(values)
        bpch_sources.append(_source_entry(bpch_info, bpch_path))
        grims_sources.append(_source_entry(grims_info, grims_path))
        alignments[str(month)] = _alignment(blocks, grims)
        if any(item["status"] != "PASS" for item in alignments[str(month)].values()):
            raise ValueError(f"{year}-{month:02d} BPCH/GRIMs 정렬 검증 실패")
        found = _issues(bpch_info)
        if found:
            issues[str(month)] = found
        sample_checks.extend({"month": month, **item} for item in _direct_sample_checks(blocks, maps))
    _verify_receipt_hashes(case, year, {"bpch": bpch_sources, "grims": grims_sources})
    lat, lon, ea_mask = grid()
    arrays = {name: np.stack(values) for name, values in monthly.items()}
    arrays.update({"year": np.asarray(year, dtype=np.int16),
                   "months": np.arange(1, 13, dtype=np.int8),
                   "month_days": np.asarray([calendar.monthrange(year, month)[1] for month in range(1, 13)], dtype=np.int8),
                   "time_start": np.asarray([f"{year}-{month:02d}-01" for month in range(1, 13)]),
                   "time_end": np.asarray([f"{year + month // 12}-{month % 12 + 1:02d}-01" for month in range(1, 13)]),
                   "lat": lat, "lon": lon, "grid_area_m2": area, "east_asia_reduction_mask": ea_mask})
    metadata = {
        "format": "NPZ", "method_version": METHOD_VERSION, "code_sha256": code_sha,
        "audit_code_sha256": audit_sha, "case_config_sha256": _digest(case_identity),
        "case": case_identity, "year": year, "calendar": "gregorian",
        "time_intervals": "월 시작 이상, 다음 달 시작 미만",
        "grid": {"shape": [94, 192], "latitude": "Gaussian, north-to-south",
                 "longitude": "0 to 358.125 degrees_east", "bpch_transform": "latitude reverse once; longitude roll +96 once"},
        "east_asia_reduction_mask": "18.1–54.9°N, 93.1–134.9°E; 418 grid-center cells",
        "older_analysis_box_not_used": "20–53°N, 95–133°E; 340 cells",
        "variables": {
            "loading_bc_mg_m2": {"units": "mg m-2", "definition": "IJ-AVG-$ tracers 34+36"},
            "loading_so2_mg_m2": {"units": "mg m-2", "definition": "IJ-AVG-$ tracer 26"},
            "loading_so4_mg_m2": {"units": "mg m-2", "definition": "IJ-AVG-$ tracer 27 only; excludes NH4 and NO3"},
            **{name: {"units": "1", "definition": f"vertical sum of {key[0]}:{key[1]} at 550 nm"} for name, key in AOD.items()},
            "aod550_total": {"units": "1", "definition": "SO4+BC+OC+sea-salt accumulation+sea-salt coarse+dust"},
            "emission_bc_anth_kg": {"units": "kg per monthly diagnostic interval", "definition": "vertical sum of BC-ANTH:34"},
            "emission_so2_anth_kg_s": {"units": "kg S per monthly diagnostic interval", "definition": "vertical sum of SO2-AN-$:26"},
        },
        "loading_formula": "sum(q_monthly * air_mass_monthly * molecular_weight / 28.97) / grid_area * 1e6",
        "limitations": ["loading은 월평균 혼합비×월평균 공기질량을 곱한 근사값이며 월평균 순간 기둥질량과 같지 않습니다.",
                        "배출 감축률과 loading 또는 AOD 변화율은 같아야 하는 판정 기준이 아닙니다."],
        "sources": {"bpch": bpch_sources, "grims": grims_sources},
        "completion": status, "grims_alignment": alignments, "diagnostic_issues": issues,
        "sample_checks": {"points_per_month": 4, "comparisons": len(sample_checks),
                          "max_abs_error": max(item["abs_error"] for item in sample_checks), "details": sample_checks},
    }
    metadata["cache_id"] = _digest({"method_version": METHOD_VERSION, "code_sha256": code_sha,
                                    "audit_code_sha256": audit_sha,
                                    "case": case_identity, "year": year, "sources": metadata["sources"]})
    return publish_cache(arrays, metadata, destination)


def inventory(config):
    rows = []
    for case in config["cases"]:
        row = {key: case.get(key) for key in ("server", "experiment", "run_id", "kind",
                                               "bpch_root", "grims_root", "completion_root")}
        roots = [case.get(key) for key in ("bpch_root", "grims_root", "completion_root")]
        if not all(roots):
            row.update(status="UNAVAILABLE", reason=case.get("unavailable_reason", "원자료 경로 없음"),
                       complete_years=[], rejected_years={})
            rows.append(row); continue
        years = set()
        for value in roots:
            root = Path(value)
            if root.is_dir():
                years.update(int(path.name) for path in root.iterdir()
                             if path.is_dir() and re.fullmatch(r"\d{4}", path.name))
        complete = []; rejected = {}
        for year in sorted(years):
            status = completion_status(case, year)
            if status["complete"]:
                complete.append(year)
            else:
                rejected[str(year)] = status["reasons"]
        row.update(status="AVAILABLE" if years else "UNAVAILABLE", complete_years=complete,
                   rejected_years=rejected)
        rows.append(row)
    return rows


def _find_case(config, selector):
    matches = [case for case in config["cases"]
               if "/".join(case.get(key, "") for key in ("server", "experiment", "run_id")) == selector]
    if len(matches) != 1:
        raise ValueError("--select는 inventory의 server/experiment/run_id를 정확히 지정해야 합니다.")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory", help="완료 증거와 12개월 구성을 읽기 전용으로 조사")
    build = sub.add_parser("build", help="실험/run_id 한 연도의 캐시 생성")
    build.add_argument("--select", required=True, help="server/experiment/run_id")
    build.add_argument("--year", required=True, type=int)
    sub.add_parser("build-all", help="모든 완료연도 처리(명시적으로 실행할 때만 동작)")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    with config_path.open() as stream:
        config = json.load(stream)
    cache_root = Path(config["cache_root"])
    if args.command == "inventory":
        print(json.dumps(inventory(config), ensure_ascii=False, indent=2))
    elif args.command == "build":
        result = build_year(_find_case(config, args.select), args.year, cache_root)
        print(result["status"], result["path"])
    else:
        for row, case in zip(inventory(config), config["cases"]):
            for year in row["complete_years"]:
                result = build_year(case, year, cache_root)
                print(result["status"], result["path"], flush=True)


def _read_valid_cache(path, expected=None, required_keys=()):
    try:
        with np.load(path, allow_pickle=False) as cache:
            if not set(required_keys).issubset(cache.files):
                raise ValueError("필수 배열 누락")
            metadata = json.loads(str(cache["metadata_json"]))
            months = np.asarray(cache["months"])
            if not np.array_equal(months, np.arange(1, 13)):
                raise ValueError("12개월이 아닙니다.")
            if "year" in cache.files and int(cache["year"]) != int(metadata["year"]):
                raise ValueError("연도 불일치")
            if required_keys:
                if any(cache[name].shape != (12, 94, 192) for name in MAP_KEYS):
                    raise ValueError("월별 지도 차원 오류")
                if cache["lat"].shape != (94,) or cache["lon"].shape != (192,):
                    raise ValueError("좌표 차원 오류")
                if cache["grid_area_m2"].shape != (94, 192):
                    raise ValueError("면적 차원 오류")
            for name in cache.files:
                values = np.asarray(cache[name])
                if values.dtype == object:
                    raise ValueError(f"object 배열: {name}")
                if values.dtype.kind in "fc" and not np.isfinite(values).all():
                    raise ValueError(f"NaN/Inf 배열: {name}")
            if expected is not None:
                for name, values in expected.items():
                    if name not in cache.files or not np.array_equal(cache[name], values):
                        raise ValueError(f"재개방 값 불일치: {name}")
        return metadata
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, json.JSONDecodeError):
        return None


def publish_cache(arrays, metadata, destination):
    destination = Path(destination).resolve()
    if destination != WORK_ROOT and WORK_ROOT not in destination.parents:
        raise ValueError("캐시는 chem_monthly_cache 작업 폴더 아래에만 저장할 수 있습니다.")
    destination.mkdir(parents=True, exist_ok=True)
    year = int(metadata["year"]); cache_id = metadata["cache_id"]
    existing = sorted(destination.glob(f"{year}.npz")) + sorted(destination.glob(f"{year}__*.npz"))
    for path in existing:
        old = _read_valid_cache(path, expected=arrays)
        if old and old.get("cache_id") == cache_id:
            return {"status": "SKIP_VALIDATED", "path": path}
    target = destination / f"{year}.npz"
    if target.exists():
        target = destination / f"{year}__{cache_id[:12]}.npz"
        counter = 2
        while target.exists():
            target = destination / f"{year}__{cache_id[:12]}_{counter}.npz"
            counter += 1
    payload = dict(arrays)
    payload["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False, sort_keys=True, allow_nan=False))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{year}.", suffix=".incomplete", dir=destination, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **payload)
            stream.flush(); os.fsync(stream.fileno())
        checked = _read_valid_cache(temporary, expected=arrays)
        if not checked or checked.get("cache_id") != cache_id:
            raise ValueError("임시 캐시 재개방 검증 실패")
        os.link(temporary, target)
        temporary.unlink()
        return {"status": "CREATED", "path": target}
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    main()

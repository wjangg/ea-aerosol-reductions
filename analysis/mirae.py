"""Rebuild MIRAE-ESM analysis inputs from the six runs' monthly NetCDF and BPCH output."""
import argparse
import calendar
import csv
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

import mirae_bpch

PACK = Path(__file__).resolve().parents[1]
SOURCES = PACK / "sources/project/ANALYSIS"
REANALYSIS = "research_reanalysis_20260921"
RUN_IDS = {
    "CTRLNS": "CTRLNS", "BCSO2": "BCSO2_r2", "CO2": "CO2_r2", "BC": "BC_r2",
    "SO2": "SO2--5419.climate1-00--36c9eaa797c141bdb27d9de1a3e32e90",
    "BCSO2_SST": "BCSO2_SST--5418.climate1-00--b0ad08d509bb4833a210034af37f526b",
}
CASES = tuple(RUN_IDS)
YEARS = tuple(range(2015, 2035))
MONTHS = tuple(range(1, 13))


def load(relative):
    path = SOURCES / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_cases(raw, overrides, bpch_dirs=(), netcdf_dirs=()):
    roots = {c: raw / (c if c == "CTRLNS" else "design_20260911/" + c) for c in CASES}
    cases = {
        c: dict(experiment=c, run_id=RUN_IDS[c], kind=c, bpch_root=str(root), grims_root=str(root),
                server="climate1" if c in ("SO2", "BCSO2_SST") else "climate2",
                completion_evidence=["twelve_paired_monthly_outputs"])
        for c, root in roots.items()
    }
    for locations, keys in ((overrides, ("bpch_root", "grims_root")),
                            (bpch_dirs, ("bpch_root",)), (netcdf_dirs, ("grims_root",))):
        for item in locations:
            case, sep, location = item.partition("=")
            if not sep or case not in cases or not location:
                raise ValueError(f"Expected CASE=PATH, got {item!r}")
            for key in keys:
                cases[case][key] = str(Path(location).expanduser().absolute())
    return cases


def monthly_files(case, year, kind):
    directory = Path(case[kind + "_root"]) / str(year)
    if kind == "grims":
        return [directory / f"grims.{year}{month:02d}.monthly.nc" for month in MONTHS]
    return [directory / f"ctm.bpch.{year}{month:02d}0100" for month in MONTHS]


def replay_completion(case, year, verify_hashes=False):
    # Replaying published output uses the paired monthly records, independent of scheduler archives.
    paths = monthly_files(case, year, "bpch") + monthly_files(case, year, "grims")
    missing = [str(path) for path in paths if not path.is_file()]
    return {"complete": not missing, "reasons": missing,
            "evidence": "12 BPCH and 12 NetCDF files; content and dates checked during extraction",
            "path": str(paths[0].parent)}


def read_land(path):
    with Dataset(path) as ds:
        land = np.asarray(ds["slimsk"][0], float) > 0.5
    # The original annmap_cache used the January 2015 CTRL mask, including high-latitude cells.
    if hashlib.sha256(land.tobytes()).hexdigest() != "c1d6a42ce7d96367df9c0a6f312fc63996776d845f5a95eecec630572f256ef8":
        raise ValueError(f"Expected the published CTRL January 2015 slimsk > 0.5 mask in {path}")
    return land


def atmosphere_year(qc, case, year, grid, land):
    paths = monthly_files(case, year, "grims")
    sources = [qc.source_stat(path) for path in paths]
    arrays = {}
    if not (qc.HERE / "grims_cache" / case["experiment"] / f"{year}.npz").is_file():
        fields = []
        for month, path in zip(MONTHS, paths):
            values, _ = qc.read_grims_month(path, year, month)
            fields.append(values)
        if sources != [qc.source_stat(path) for path in paths]:
            raise RuntimeError(f"Monthly inputs changed during extraction: {case['experiment']} {year}")
        arrays = {k: np.stack([m[k] for m in fields]) for k in qc.GRIMS_VARIABLES}
        arrays.update(year=np.int16(year), months=np.asarray(MONTHS, dtype=np.int8), lat=grid["lat"],
                      lon=grid["lon"], land=land,
                      month_days=np.array([calendar.monthrange(year, m)[1] for m in MONTHS], dtype=np.int8))
    status, path, _ = qc.publish_grims_year(case, year, arrays, sources)
    return status, path


def cache_stage(args, cases, work):
    do_atmosphere = args.stage in ("all", "atmosphere")
    do_chemistry = args.stage in ("all", "chemistry")
    if do_atmosphere:
        qc = load(f"{REANALYSIS}/01_data_qc/run_data_qc.py")
        qc.HERE = work / "qc"
        grid = qc.contract_masks()
        land = read_land(args.land_source or args.raw / "CTRL/2015/grims.201501.monthly.nc")
    if do_chemistry:
        chem = load("chem_monthly_cache/chem_monthly_cache.py")
        chem.WORK_ROOT = work / "chemistry"
        chem.completion_status = replay_completion
        bpch_reader = None
        if not args.full_audit:
            chem.WORK_ROOT = work / "chemistry_selected"
            fingerprint = hashlib.sha256(Path(mirae_bpch.__file__).read_bytes()).hexdigest()
            chem.METHOD_VERSION = "mirae-selected-bpch-v1-" + fingerprint[:16]
            chem._source_entry = mirae_bpch.source_entry
            bpch_reader = mirae_bpch.read_selected
    for name in args.case or CASES:
        for year in args.year or YEARS:
            if do_atmosphere:
                status, path = atmosphere_year(qc, cases[name], year, grid, land)
                print(status, path, flush=True)
            if do_chemistry:
                result = chem.build_year(cases[name], year, chem.WORK_ROOT, bpch_reader=bpch_reader)
                print(result["status"], result["path"], flush=True)
                # The original publisher can retain multiple versions of a year. Record its exact selection.
                selected = work / "selected_chemistry" / name / f"{year}.txt"
                selected.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile("w", dir=selected.parent, delete=False) as tmp:
                    tmp.write(str(result["path"].relative_to(work)) + "\n")
                Path(tmp.name).replace(selected)


def products(cases, work, inputs):
    model = work / "diagnostics" / REANALYSIS
    qc_dir = work / "qc"
    climate = load(f"{REANALYSIS}/03_climate_response/climate_response.py")
    rad = load(f"{REANALYSIS}/02_chem_radiation/chem_radiation.py")
    evap = load("evpr_moistening_20261103/analyze_evpr.py")
    a3 = load("feedback_followup_20261020/A3/a3_analysis.py")
    climate.QC = rad.QC = evap.QC = qc_dir
    climate.HERE = model / "03_climate_response"
    rad.HERE = model / "02_chem_radiation"
    evap.MODEL = a3.OLD = model
    evap.HERE = model.parent / "evpr_moistening_20261103"
    a3.HERE = model.parent / "feedback_followup_20261020/A3"
    for folder in (qc_dir, climate.HERE, rad.HERE, evap.HERE, a3.HERE, inputs):
        folder.mkdir(parents=True, exist_ok=True)

    registry = {name: dict(internal_experiment=name, logical_experiment=rad.PAPER[name],
                           run_id=case["run_id"], origin_server=case["server"],
                           current_input_root=case["grims_root"]) for name, case in cases.items()}
    nc_entries, chem_entries = {}, {}
    qc = load(f"{REANALYSIS}/01_data_qc/run_data_qc.py")
    for name, case in cases.items():
        for year in YEARS:
            common = dict(experiment=name, run_id=case["run_id"], year=year)
            nc_path = qc_dir / "grims_cache" / name / f"{year}.npz"
            selected = work / "selected_chemistry" / name / f"{year}.txt"
            if not nc_path.is_file() or not selected.is_file():
                raise FileNotFoundError(f"Build the atmosphere and chemistry caches for {name} {year} first")
            chem_path = work / selected.read_text().strip()
            with np.load(chem_path) as z:
                meta = json.loads(str(z["metadata_json"]))
            if (meta["case"]["experiment"], meta["case"]["run_id"], meta["year"]) != (name, case["run_id"], year):
                raise ValueError(f"Selected chemistry cache identity mismatch: {chem_path}")
            if not all(qc.relocated_source_stats_match(meta["sources"][kind], case[kind + "_root"], kind, year)
                       for kind in ("grims", "bpch")):
                raise ValueError(f"Raw files differ from the selected chemistry cache: {name} {year}")
            nc_entries[name, year] = dict(**common, path=str(nc_path), status="CREATED")
            chem_entries[name, year] = dict(**common, path=str(chem_path), status="AVAILABLE",
                                            extraction_method=meta["method_version"])
    qc_files = {
        "source_registry.json": {"records": list(registry.values())},
        "grims_cache_index.json": {"method_version": "session1-grims-monthly-v1", "entries": list(nc_entries.values())},
        "cache_index.json": {"method_version": "chem-monthly-cache-v1", "entries": list(chem_entries.values())},
    }
    for filename, obj in qc_files.items():
        (qc_dir / filename).write_text(json.dumps(obj, indent=2) + "\n")

    # A3 reads the QC index from the original directory structure.
    (model / "01_data_qc").mkdir(exist_ok=True)
    for name in ("source_registry.json", "grims_cache_index.json"):
        shutil.copyfile(qc_dir / name, model / "01_data_qc" / name)
    bpch_registry = {c: dict(r, current_input_root=cases[c]["bpch_root"]) for c, r in registry.items()}
    rad_path, _ = rad.validate_absorption_cache(bpch_registry)
    maps, legacy, grid, masks = rad.load_maps(chem_entries, nc_entries, rad_path)
    rad.series_and_summaries(maps, grid, masks, registry)
    del maps, legacy
    maps, grid, masks, _ = climate.load_climate_data()
    climate.build_series_and_main_tables(maps, grid, masks, registry)
    climate.build_humidity_decomposition(maps, grid, masks)
    reconcile = load("feedback_followup_20261020/A4/reconcile_a4.py")
    with (climate.HERE / "humidity_decomposition.csv").open() as summaries, (
            climate.HERE / "humidity_decomposition_annual.csv").open() as annual:
        reconcile.grims_terms(list(csv.DictReader(summaries)), list(csv.DictReader(annual)))

    # prepare_v3.py's five maps use the 20 yearly JJA T and q means in this order.
    means = {case: np.mean(np.stack((maps[case]["tas"], maps[case]["huss"]), axis=1), axis=0)
             for case in cases}
    poster = model.parent / "agu26_poster_20261102"
    poster.mkdir(exist_ok=True)
    np.savez_compressed(poster / "grims_five_cases_2015_2034.npz",
                        **{c: means[c] - means["CTRLNS"] for c in cases if c != "CTRLNS"},
                        **{k: grid[k] for k in ("lat", "lon", "land")})
    evap.load_evaporation(maps, grid)
    evap.summarize(maps, grid, masks)
    del maps
    a3.main()
    with (a3.HERE / "availability.csv").open() as stream:
        missing = [r["experiment"] for r in csv.DictReader(stream) if r["complete"] != "True"]
    if missing:
        raise ValueError(f"Missing published A3 experiment(s): {missing}")

    with (work / "monthly_files.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("experiment", "run_id", "year", "month", "filename"))
        for name in CASES:
            for year in YEARS:
                files = monthly_files(cases[name], year, "grims")
                for month in climate.JJA:
                    writer.writerow((name, RUN_IDS[name], year, month, files[month - 1]))
    with (work / "chemistry_files.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("experiment", "year", "filename"))
        writer.writerows((c, y, row["path"]) for (c, y), row in chem_entries.items())
    commands = [
        ("prepare_cloud.py", work / "monthly_files.csv", work, nc_entries["CTRLNS", 2015]["path"], inputs / "cloud_monthly.csv"),
        ("prepare_maps.py", qc_dir / "grims_cache", work / "chemistry_files.csv", work, rad_path, inputs / "mirae_jja_maps.npz"),
        ("prepare_regional.py", model.parent, inputs / "regional_annual.csv"),
    ]
    for name, *args in commands:
        subprocess.run([sys.executable, "-B", str(PACK / "analysis" / name), *map(str, args)], check=True)
    for filename in (
        poster / "grims_five_cases_2015_2034.npz", a3.HERE / "summary.csv",
        rad.HERE / "chemistry_summary.csv", rad.HERE / "radiation_summary.csv",
        climate.HERE / "response_summary.csv", climate.HERE / "humidity_decomposition_annual.csv",
    ):
        target = inputs / "figure_data/project/ANALYSIS" / filename.relative_to(model.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(filename, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Archive root containing CTRLNS/, CTRL/ and design_20260911/")
    parser.add_argument("output", type=Path, help="Destination for work/ and inputs/")
    parser.add_argument("--case-dir", action="append", default=[], metavar="CASE=PATH",
                        help="Override a run's directory containing YEAR/ folders (repeatable)")
    parser.add_argument("--bpch-dir", action="append", default=[], metavar="CASE=PATH",
                        help="BPCH year directories when stored separately (repeatable)")
    parser.add_argument("--netcdf-dir", action="append", default=[], metavar="CASE=PATH",
                        help="NetCDF year directories when stored separately (repeatable)")
    parser.add_argument("--land-source", type=Path, help="Legacy CTRL January 2015 monthly NetCDF")
    parser.add_argument("--stage", choices=["all", "atmosphere", "chemistry", "products"], default="all")
    parser.add_argument("--full-audit", action="store_true",
                        help="When building chemistry caches, also read and hash the unused BPCH payloads")
    parser.add_argument("--case", nargs="+", choices=CASES, help="Build caches for selected runs")
    parser.add_argument("--year", nargs="+", choices=YEARS, type=int, metavar="YYYY",
                        help="Build caches for selected years from 2015 through 2034")
    args = parser.parse_args()
    if args.stage == "products" and (args.case or args.year):
        parser.error("the products stage requires all six experiments and 20 years")
    args.raw = args.raw.expanduser().absolute()
    args.output = args.output.expanduser().resolve()
    cases = raw_cases(args.raw, args.case_dir, args.bpch_dir, args.netcdf_dir)
    protected = [args.raw.resolve(), *(Path(c[k]).resolve() for c in cases.values()
                                       for k in ("bpch_root", "grims_root")),
                 PACK / "sources", PACK / "inputs", PACK / "analysis", PACK / "reference"]
    if args.output == PACK or any(p == args.output or p in args.output.parents for p in protected):
        parser.error("Choose a separate output directory outside the source and input directories")
    work = args.output / "work"
    if args.stage != "products":
        cache_stage(args, cases, work)
    if args.stage == "products" or (args.stage == "all" and not (args.case or args.year)):
        products(cases, work, args.output / "inputs")


if __name__ == "__main__":
    main()

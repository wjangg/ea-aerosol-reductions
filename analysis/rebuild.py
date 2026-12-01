"""Build the manuscript input tree from separately supplied raw data archives."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STAGES = ("observations", "forcing", "ramip-cache", "ramip", "mirae")
REQUIRED = {
    "observations": ("era5", "land_mask", "modis"),
    "forcing": ("noaa_co2", "cmip_co2", "ceds_bc", "ceds_so2", "ramip", "oisst", "control_sst", "emission_design"),
    "ramip-cache": ("ramip",),
    "ramip": ("land_mask",),
    "mirae": ("mirae",),
}


def run(name, *args):
    cmd = [sys.executable, "-B", str(HERE / name), *map(str, args)]
    print(f"Running {name}", *args, flush=True)
    subprocess.run(cmd, check=True)


def install(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def observations(paths, work, figs):
    obs = work / "observations"
    obs.mkdir(parents=True, exist_ok=True)
    raw = ("--raw-root", paths["era5"])
    mask = ("--land-mask", paths["land_mask"])
    for stage in ("frequency", "trends", "subset"):
        run("era5.py", stage, *raw, *mask, "--out", obs)
    subset = ("--subset", obs / "era5_monthly_subset.nc")
    run("era5.py", "sections", *raw, *subset, "--out", obs)
    for stage in ("wet-bulb", "decomposition"):
        run("era5.py", stage, *subset, "--out", obs)
    run("modis_aod.py", paths["modis"], paths["land_mask"], obs / "annual_aod.csv",
        "--comparison-out", obs / "modis_anomalies.csv", "--map-out", obs / "modis_map.npz")

    destinations = {
        "era5_northern_land_1999_2011.npz": "agu26_poster_20261102",
        "era5_global_physical_trends.npz": "discussion_overview_20261028/global_globe",
        "fig01_physical_trends.npz": "physical_units_figures_20261021/fig1",
        "era5_monthly_subset.nc": "era5_humidity_followup_20260910",
        "ea_sections.nc": "era5_moistening_deck_20260930",
        "era5_series.csv": "monthly_tw_20261003",
        "era5_summary.csv": "monthly_tw_20261003",
        "era5_trend_maps.nc": "monthly_tw_20261003",
        "annual_aod.csv": "modis_2003_preview_20261113",
    }
    for name, directory in destinations.items():
        install(obs / name, figs / directory / name)
    compound = figs / "part1_compound"
    install(obs / "era5_cc_metrics.csv", compound / "moisture_circ_metrics.csv")
    with np.load(obs / "hot_humid.npz") as freq, np.load(obs / "modis_map.npz") as aod:
        np.savez_compressed(compound / "fig4panel_data.npz", **freq, **aod)


def forcing(paths, work, inputs, figs):
    run("forcing.py", "co2", paths["noaa_co2"], paths["cmip_co2"], figs / "input_validation_baseline/tables")
    run("forcing.py", "ceds", paths["ceds_bc"], paths["ceds_so2"], inputs)
    run("forcing.py", "sst", paths["ramip"], paths["oisst"], paths["control_sst"], work / "sst")
    install(work / "sst/dsst_metrics_tos.csv", inputs / "dsst_metrics_tos.csv")
    run("prepare_emissions.py", paths["emission_design"], figs / "manuscript_emission_scale_20261023")


def ramip(paths, work, inputs, cache):
    output = work / "ramip"
    modis = work / "observations/modis_anomalies.csv"
    if not modis.is_file():
        raise FileNotFoundError(f"Run the observations stage first to create {modis}")
    for stage in ("regional", "maps", "aod", "cc"):
        run("ramip.py", stage, "--cache-root", cache, "--land-mask", paths["land_mask"],
            "--output", output / stage)
    run("ramip.py", "assemble", "--regional", output / "regional", "--maps", output / "maps",
        "--aod", output / "aod", "--cc", output / "cc", "--modis", modis, "--output", inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, help="JSON raw paths. Relative paths start at the JSON file.")
    parser.add_argument("output", type=Path, help="Directory for inputs/ and intermediate files.")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES,
                        help="Run selected stages in dependency order. By default run all five.")
    args = parser.parse_args()
    config = json.loads(args.paths.read_text())
    paths = {key: (args.paths.parent / Path(value).expanduser()).resolve() for key, value in config.items()}
    for stage in args.stages:
        for key in REQUIRED[stage]:
            if key not in paths or not paths[key].exists():
                parser.error(f"{stage} requires an existing {key} path (got {paths.get(key)})")
    if "ramip_cache" in paths and "ramip-cache" in args.stages:
        parser.error("An existing ramip_cache is read-only. Omit the ramip-cache stage or remove that key.")
    root = args.output.resolve()
    protected = [HERE.parent / name for name in ("analysis", "figures", "tables", "sources", "inputs", "reference")]
    if root == HERE.parent or any(root.is_relative_to(src) for src in (*protected, *paths.values())):
        parser.error("Choose an output directory separate from the source and input data.")
    inputs, work = root / "inputs", root / "work"
    figs = inputs / "figure_data/project/ANALYSIS"
    cache = paths.get("ramip_cache", work / "ramip_cache")
    root.mkdir(parents=True, exist_ok=True)
    # Keep intermediates tied to the archive selection when running stages separately.
    stored = root / "raw_paths.json"
    selected = json.dumps({k: str(p) for k, p in paths.items()}, sort_keys=True, indent=2) + "\n"
    if stored.exists() and stored.read_text() != selected:
        parser.error("The existing output uses different data paths. Choose a new output directory.")
    if not stored.exists() and any(root.iterdir()):
        parser.error("Choose an empty directory for the first stage.")
    if not stored.exists():
        stored.write_text(selected)
    for stage in STAGES:
        if stage not in args.stages:
            continue
        if stage == "observations":
            observations(paths, work, figs)
        elif stage == "forcing":
            forcing(paths, work, inputs, figs)
        elif stage == "ramip-cache":
            run("ramip.py", "cache", "--raw-root", paths["ramip"], "--cache-root", cache)
        elif stage == "ramip":
            ramip(paths, work, inputs, cache)
        else:
            mask = ["--land-source", paths["mirae_land_source"]] if "mirae_land_source" in paths else []
            run("mirae.py", paths["mirae"], root, *mask)


if __name__ == "__main__":
    main()

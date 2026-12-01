"""Render the published panels from the archived plotters and staged numerical inputs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PACK = Path(__file__).resolve().parents[1]
FIGURES = {
    "1": ("fig01_observed", "fig01_observed"),
    "2": ("fig02_variable_hatching", "fig02_ramip"),
    "3": ("fig03_filled_markers", "fig03_grims_tq_sst"),
    "4": ("fig04_five_cases", "fig04_radiation_energy_humidity"),
    "S1": ("figS07_tw", "figS01_wet_bulb"),
    "S2": ("figS02_humidity_structure", "figS02_era5_humidity_structure"),
    "S3": ("supp_observed_aod", "figS03_observed_aod"),
    "S4": ("a1_means", "figS04_ramip_mean_response"),
    "S5": ("figS02_ramip_cc", "figS05_ramip_cc"),
    **{
        f"S{i}": (name, name)
        for i, name in enumerate(
            (
                "figS06_regional_aod_clear_sky",
                "figS07_energy_maps",
                "figS08_species_optics",
                "figS09_species_tq",
            ),
            6,
        )
    },
}


def stage_files(stage, inputs):
    import cartopy

    replacements = {
        "/home/ginseng15/GRIMs_fixedSST": str(stage / "project"),
        "/home/ginseng15/task2": str(stage / "task2"),
        "/home/ginseng15/.local/share/cartopy": str(cartopy.config["data_dir"]),
        "/geodata3": str(stage / "geodata3"),
        "/metdata3": str(stage / "metdata3"),
        "/geodata1": str(stage / "geodata1"),
        "/data2/": str(stage / "data2") + "/",
    }
    for src in (PACK / "sources").rglob("*.py"):
        dest = stage / src.relative_to(PACK / "sources")
        dest.parent.mkdir(parents=True, exist_ok=True)
        code = src.read_text()
        for old, new in replacements.items():
            code = code.replace(old, new)
        dest.write_text(code)
    figure_data = inputs / "figure_data"
    if not figure_data.is_dir():
        raise FileNotFoundError(figure_data)
    for src in figure_data.rglob("*"):
        if src.is_file():
            dest = stage / src.relative_to(figure_data)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(src)


def load(path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("paper_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mirae_fields(archive):
    """Recover the year axis for uncertainty estimates, also used in the map hatching."""
    grid = {k: archive[k] for k in ("lat", "lon", "land")}
    maps = {}
    for case in ("CTRLNS", "CO2", "BCSO2", "BCSO2_SST", "BC", "SO2"):
        maps[case] = {
            k: archive[f"{case}_{k}"]
            for k in (
                "tas",
                "huss",
                "swnet",
                "lwnet",
                "hfss",
                "hfls",
                "aod550_bc",
                "aod550_so4",
                "irf_toa",
                "irf_sfc",
            )
            if f"{case}_{k}" in archive
        }
    return grid, maps


def render(target, stage, inputs, check_pixels):
    import numpy as np
    import matplotlib.pyplot as plt

    a = stage / "project/ANALYSIS"
    if target == "1":
        load(a / "modis_2003_preview_20261113/render_fig1.py").figure1()
    elif target == "2":
        load(a / "grims_bivariate_figures_20261115/render_ramip.py").main(check_pixels=check_pixels)
    elif target in ("3", "4"):
        m = load(a / "grims_layout_review_20261116/single_matrix_four_panels.py")
        with plt.rc_context(m.paper.RC):
            if target == "4":
                m.figure4()
            else:
                with np.load(inputs / "mirae_jja_maps.npz") as cache:
                    tests = {}
                    for case, expected in m.source.previous.items():
                        fields = [
                            m.source.climate.map_difference(
                                cache[f"{case}_{k}"], cache[f"CTRLNS_{k}"]
                            )
                            for k in ("tas", "huss")
                        ]
                        np.testing.assert_allclose(
                            [d for d, _ in fields], expected, atol=1e-9, rtol=0
                        )
                        tests[case] = (None, np.stack([p for _, p in fields]))
                m.source.fields = lambda *, include_pvalues: tests
                m.figure3()
    elif target in ("S1", "S2"):
        m = load(a / "figure_list_20261003/build_compact.py")
        m.OUT.mkdir(parents=True, exist_ok=True)
        if target == "S1":
            m.save(m.wet_bulb(), "figS07_tw", 3)
        else:

            def save(fig, name, panels):
                m.manuscript_style(fig, name)
                fig.savefig(
                    stage / (name + ".pdf"),
                    dpi=240,
                    bbox_inches="tight",
                    pad_inches=0.07,
                )

            m.save = save
            m.humidity_structure()
    elif target == "S3":
        load(
            a / "figure_revision_preview_v6_20261104/render_figures.py"
        ).supplementary_aod()
    elif target == "S4":
        m = load(
            stage
            / "project/.worktrees/era5-moistening-20260929/figures/feedback_A1_A4_20261020/render.py"
        )
        fig, _ = m.make_figure(
            json.loads((m.HERE / "data.json").read_text()), "a1_means"
        )
        fig.savefig(stage / "a1_means.pdf", facecolor="white")
    elif target == "S5":
        m = load(a / "s1_s2_cc_revision_20261021/render.py")
        fig = m.make_figure(json.loads((m.HERE / "cc_values.json").read_text()), check_pixels=check_pixels)
        with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
            fig.savefig(
                stage / "figS02_ramip_cc.pdf",
                dpi=300,
                bbox_inches="tight",
                pad_inches=0.07,
            )
    else:
        m = load(a / "supplementary_revision_20261104/render_supplementary.py")
        m.OUT = stage
        native = m.m.module(a / "kms_poster_sst_20261005/render.py", "native_maps").r
        native.COLORS.update(m.m.COLORS)
        native.LABELS.update(m.m.LABELS)
        summary = m.m.summaries()
        with plt.rc_context(m.m.RC):
            if target == "S6":
                m.regional(summary)
                return
            with np.load(inputs / "mirae_jja_maps.npz") as cache:
                ref, maps = mirae_fields(cache)
            if target == "S7":
                m.energy(native, maps, ref, summary)
            elif target == "S8":
                for row in m.m.rows(
                    m.m.MODEL / "02_chem_radiation/chemistry_summary.csv"
                ):
                    if row["region"] == "ea_land" and row["season"] == "JJA":
                        summary[
                            row["metric"], row["contrast"].removesuffix("-CTRLNS")
                        ] = row
                m.optics(native, maps, ref, summary)
            else:
                fields = {
                    (case, k): native.style.map_difference(
                        maps[case][k], maps["CTRLNS"][k]
                    )
                    for case in ("BC", "SO2")
                    for k in ("tas", "huss")
                }
                m.species(native, ref, fields)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "figures", nargs="*", help="Figure identifiers, e.g. 1 4 S6. Default: all."
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True, help="Complete analysis input directory.")
    p.add_argument("--check-pixels", action="store_true",
                   help="Check Fig. 2 and Fig. S5 against reference PNGs supplied under --inputs/figure_data.")
    args = p.parse_args()
    args.inputs = args.inputs.resolve()
    targets = args.figures or list(FIGURES)
    for target in targets:
        if target not in FIGURES:
            p.error(f"Unknown figure {target}")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if len(targets) > 1:
        for target in targets:
            cmd = [sys.executable, "-B", __file__, target, "--output", str(args.output),
                   "--inputs", str(args.inputs)]
            if args.check_pixels:
                cmd.append("--check-pixels")
            subprocess.run(cmd, check=True)
        return
    target = targets[0]
    with tempfile.TemporaryDirectory(prefix="east_asia_fig_") as tmp:
        stage = Path(tmp)
        os.environ.setdefault("MPLCONFIGDIR", str(stage / "mpl"))
        stage_files(stage, args.inputs)
        render(target, stage, args.inputs, args.check_pixels)
        orig, final = FIGURES[target]
        (pdf,) = stage.rglob(orig + ".pdf")
        shutil.copyfile(pdf, args.output / (final + ".pdf"))


if __name__ == "__main__":
    main()

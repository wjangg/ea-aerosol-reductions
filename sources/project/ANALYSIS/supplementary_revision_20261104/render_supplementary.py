"""Reassemble approved SI using the existing numerical inputs and native artists."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-si-20261104-mpl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
A = HERE.parent
PROJECT = HERE / "project"
OUT = PROJECT / "manuscript_working/figures/supplementary"
PREV = A / "manuscript_restructure_poster_20261103/project/manuscript_working/figures/supplementary"
MAIN = A / "figure_revision_preview_v6_20261104"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


m = load(MAIN / "render_figures.py", "approved_main_figures")
plt, np = m.plt, m.np
RECORD = {"copies": {}, "native_maps": []}


def signature(fig):
    return [(ax, [(c, np.ma.copy(c.get_array()), np.array(c.get_offsets()),
                   np.array(c.norm.boundaries) if hasattr(c.norm, "boundaries") else None)
                  for c in ax.collections])
            for ax in fig.axes if hasattr(ax, "projection")]


def check_signature(saved):
    for ax, collections in saved:
        for c, values, offsets, levels in collections:
            np.testing.assert_array_equal(c.get_array(), values)
            np.testing.assert_array_equal(c.get_offsets(), offsets)
            if levels is not None:
                np.testing.assert_array_equal(c.norm.boundaries, levels)


def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_text() in list("abcdefgh") and ax.get_title():
                assert not text.get_window_extent(renderer).overlaps(ax.title.get_window_extent(renderer))
    for ext, dpi in (("pdf", 260), ("png", 190)):
        fig.savefig(OUT / f"{name}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)
    print("Rendered", name, flush=True)


def copy_unchanged():
    OUT.mkdir(parents=True, exist_ok=True)
    # The earlier filenames remain only in the source checkout and Git baseline.
    for path in OUT.glob("*.pdf"):
        path.unlink()
    pairs = {
        "figS01_wet_bulb": "figS01_wet_bulb",
        "figS03_era5_humidity_structure": "figS02_era5_humidity_structure",
        "figS04_ramip_mean_response": "figS04_ramip_mean_response",
        "figS05_ramip_cc": "figS05_ramip_cc",
    }
    for source, target in pairs.items():
        shutil.copy2(PREV / (source + ".pdf"), OUT / (target + ".pdf"))
        RECORD["copies"][target] = dict(source=str(PREV / (source + ".pdf")),
            sha256=hashlib.sha256((OUT / (target + ".pdf")).read_bytes()).hexdigest())
    for ext in ("pdf", "png"):
        shutil.copy2(MAIN / ("supp_observed_aod." + ext), OUT / ("figS03_observed_aod." + ext))
    RECORD["copies"]["figS03_observed_aod"] = dict(source=str(MAIN / "supp_observed_aod.pdf"),
        sha256=hashlib.sha256((OUT / "figS03_observed_aod.pdf").read_bytes()).hexdigest())


def regional(summary):
    for row in m.rows(m.MODEL / "02_chem_radiation/chemistry_summary.csv"):
        if row["region"] == "ea_land" and row["season"] == "JJA":
            summary[row["metric"], row["contrast"].removesuffix("-CTRLNS")] = row
    fig = plt.figure(figsize=(9.4, 3.9))
    for j, (key, title, cases) in enumerate((
            ("aod550_total", "Total AOD", ("BCSO2", "BC", "SO2")),
            ("clear", "Net surface SW (clear sky)", ("CO2", "BCSO2", "BC", "SO2")))):
        ax = fig.add_axes([.105 + .46*j, .31, .39, .54])
        m.response_panel(ax, summary, (key,), ("",), cases, "ab"[j], title, figure="S6")
        if j == 0:
            ax.set_xlabel("")
    fig.legend(handles=[m.Line2D([], [], color=m.COLORS[c], marker="o", lw=1.35, label=m.LABELS[c])
                        for c in ("CO2", "BCSO2", "BC", "SO2")],
               loc="center", bbox_to_anchor=(.53, .115), frameon=False, ncol=4,
               fontsize=10.5, handlelength=2.4, columnspacing=1.6)
    save(fig, "figS06_regional_aod_clear_sky")


def checked_map(native, maps, ref, keys, cases, expected):
    fig, records = native.build_map(maps, ref, keys, cases)
    for record in records:
        row = expected[record["metric"], record["case"]]
        np.testing.assert_allclose(
            [record["mean"], record["mean"]-record["ci95_half"], record["mean"]+record["ci95_half"], record["p"]],
            [float(row[k]) for k in ("difference", "ci95_low", "ci95_high", "p")], atol=1e-9, rtol=0)
    RECORD["native_maps"].extend(records)
    return fig


def energy(native, maps, ref, expected):
    keys = ("swnet", "lwnet", "hfss", "hfls")
    cases = ("CO2", "BCSO2")
    fig = checked_map(native, maps, ref, keys, cases, expected)
    original = signature(fig)
    axes = list(fig.axes)
    fig.set_size_inches(8.4, 10)
    for i, (key, title) in enumerate(zip(keys, ("Net SW", "Net LW", "Sensible heat", "Latent heat"))):
        group, col = divmod(i, 2)
        a, b, forest, cax = axes[i*4:i*4+4]
        forest.remove()
        for row, ax in enumerate((a, b)):
            for text in list(ax.texts):
                text.remove()
            ax.set_title("")
            ax.set_position([.13 + col*.435, (.815, .61, .32, .115)[group*2+row], .365, .17])
            ax.set_anchor("N")
            ax.tick_params(labelleft=col == 0, labelbottom=row == 1, labelsize=10)
            m.panel(ax, chr(97+group*4+row*2+col), title if row == 0 else "")
            if col == 0:
                ax.text(-.25, .5, m.LABELS[cases[row]], transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=11, weight="bold", color=m.COLORS[cases[row]])
            for line in list(ax.lines):
                if np.array_equal(line.get_xdata(), [95, 133, 133, 95, 95]) and (i != 0 or row != 0):
                    line.remove()
        cax.clear()
        cax.set_position([.13+col*.435, .575 if group == 0 else .055, .365, .012])
        cb = fig.colorbar(a.collections[0], cax=cax, orientation="horizontal", ticks=native.ROWS[key][4], extend="both")
        cb.set_label(r"W m$^{-2}$", fontsize=10)
        cb.ax.tick_params(labelsize=10)
    check_signature(original)
    save(fig, "figS07_energy_maps")


def optics(native, maps, ref, expected):
    keys = ("aod550_bc", "aod550_so4", "irf_toa", "irf_sfc")
    cases = ("BC", "SO2", "BCSO2")
    fig = checked_map(native, maps, ref, keys, cases, expected)
    original = signature(fig)
    axes = list(fig.axes)
    fig.set_size_inches(8.4, 10.1)
    keep = {0, 4, 6, 9, 10, 11, 12, 14, 15, 16, 17, 19}
    for i, ax in enumerate(axes):
        if i not in keep:
            ax.remove()
    for i, (idx, cbidx, title) in enumerate(((0, 4, "BC AOD"), (6, 9, "Sulfate AOD"))):
        ax = axes[idx]
        for text in list(ax.texts):
            text.remove()
        ax.set_title("")
        ax.set_position([.14+i*.435, .82, .35, .15])
        ax.set_anchor("N")
        ax.tick_params(labelleft=i == 0, labelbottom=False, labelsize=10)
        m.panel(ax, "ab"[i], title+" "+m.LABELS[cases[i]])
        ax.title.set_fontsize(11)
        ax.title.set_color(m.COLORS[cases[i]])
        cax = axes[cbidx]
        cax.clear()
        cax.set_position([.14+i*.435, .787, .35, .01])
        cb = fig.colorbar(ax.collections[0], cax=cax, orientation="horizontal", ticks=native.ROWS[keys[i]][4], extend="both")
        cb.ax.tick_params(labelsize=9)
    for col, key in enumerate(("irf_toa", "irf_sfc")):
        for row, case in enumerate(cases):
            ax = axes[10+col*5+row]
            for text in list(ax.texts):
                text.remove()
            ax.set_title("")
            ax.set_position([.14+col*.435, .585-row*.215, .35, .15])
            ax.set_anchor("N")
            ax.tick_params(labelleft=col == 0, labelbottom=row == 2, labelsize=10)
            m.panel(ax, chr(99+row*2+col), (r"TOA $\Delta$DRE" if col == 0 else r"Surface $\Delta$DRE") if row == 0 else "")
            if col == 0:
                ax.text(-.27, .5, m.LABELS[case], transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=11, weight="bold", color=m.COLORS[case])
        cax = axes[14+col*5]
        cax.clear()
        cax.set_position([.14+col*.435, .075, .35, .012])
        cb = fig.colorbar(ax.collections[0], cax=cax, orientation="horizontal", ticks=native.ROWS[key][4], extend="both")
        cb.set_label(r"W m$^{-2}$", fontsize=10)
        cb.ax.tick_params(labelsize=10)
    for ax in [axes[i] for i in (6, 10, 11, 12, 15, 16, 17)]:
        for line in list(ax.lines):
            if np.array_equal(line.get_xdata(), [95, 133, 133, 95, 95]):
                line.remove()
    check_signature(original)
    save(fig, "figS08_species_optics")


def species(native, ref, fields):
    fig = plt.figure(figsize=(9.4, 5.4))
    for j, key in enumerate(("tas", "huss")):
        x = .105+.46*j
        for i, case in enumerate(("BC", "SO2")):
            title = (r"$\mathbf{T_{2m}}$" if j == 0 else r"$\mathbf{q_{2m}}$") if i == 0 else ""
            ax, image, ticks = m.climate_map(fig, [x, .59-.39*i, .39, .335], native, ref, fields,
                case, key, "abcd"[2*i+j], title, left=j == 0, bottom=i == 1, box=i == j == 0)
            if j == 0:
                ax.text(-.22, .5, m.LABELS[case], transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=12, color=m.COLORS[case], weight="bold")
        m.colorbar(fig, [x, .115, .39, .014], image, ticks,
                   r"$\Delta T_{2m}$ [K]" if j == 0 else r"$\Delta q_{2m}$ [g kg$^{-1}$]")
    save(fig, "figS09_species_tq")


def main():
    copy_unchanged()
    native, ref, fields, expected = m.grims_fields()
    native.COLORS.update(m.COLORS)
    native.LABELS.update(m.LABELS)
    with plt.rc_context(m.RC):
        regional(expected)
        species(native, ref, fields)
        climate = m.module(m.MODEL / "03_climate_response/climate_response.py", "si_climate")
        maps, cref, _, _ = climate.load_climate_data()
        energy(native, maps, cref, expected)
        chemistry = m.module(m.MODEL / "02_chem_radiation/chem_radiation.py", "si_chemistry")
        _, chem_entries = chemistry.load_cache_entries("cache_index.json")
        _, grims_entries = chemistry.load_cache_entries("grims_cache_index.json", "CREATED")
        cache_paths = [Path(row["path"]) for name in ("cache_index.json", "grims_cache_index.json")
                       for row in json.loads(m.protect(m.MODEL / "01_data_qc" / name).read_text())["entries"]]
        cache_stats = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in cache_paths}
        all_chem, _, chemref, _ = chemistry.load_maps(chem_entries, grims_entries,
            m.protect(m.MODEL / "02_chem_radiation/absorption_radiation_jja.npz"))
        optics(native, all_chem["JJA"], chemref, expected)
        assert cache_stats == {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in cache_paths}
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha for path, sha in m.INPUTS.items())
    RECORD.update(status="PASS", inputs_unchanged=True, main_style_audit=m.AUDIT, source_sha256=m.INPUTS,
                  source_fields_stippling_and_levels_preserved=True,
                  output_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob("*.pdf")})
    (HERE / "render_validation.json").write_text(json.dumps(RECORD, indent=2)+"\n")
    print("PASS: nine SI figures, seven regional intervals, native grids and stippling preserved.", flush=True)


if __name__ == "__main__":
    main()

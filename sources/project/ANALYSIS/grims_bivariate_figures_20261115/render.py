"""Bivariate alternatives to manuscript Figs. 3 and 5 on the original GRIMs grid."""
import csv
import importlib.util
import json
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
A = HERE.parent
MODEL = A / "research_reanalysis_20260921"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


climate = load(MODEL / "03_climate_response/climate_response.py")
palette = load(A / "part1_compound/fig_bivariate_trend_p1.py")
proof = load(A / "figure_revision_preview_v6_20261104/render_figures.py")
with (MODEL / "03_climate_response/response_summary.csv").open() as f:
    summary = {(r["metric"], r["contrast"].removesuffix("-CTRLNS")): r
               for r in csv.DictReader(f) if r["region"] == "ea_land" and r["season"] == "JJA"}
with np.load(A / "agu26_poster_20261102/grims_five_cases_2015_2034.npz") as saved:
    lat, lon, land = (saved[k] for k in ("lat", "lon", "land"))
    previous = {case: saved[case] for case in ("CO2", "BCSO2", "BCSO2_SST")}
land = land.astype(bool)
lon2, lat2 = np.meshgrid(lon, lat)
ea = land & (lon2 >= 95) & (lon2 <= 133) & (lat2 >= 20) & (lat2 <= 53)
weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], land.shape)
assert ea.sum() == 274
TM, QM = .5, .4
T = r"$\Delta T_{2m}$ (K)"
Q = r"$\Delta q_{2m}$ (g kg$^{-1}$)"
LH = r"latent heat flux (W m$^{-2}$)"
PR = ccrs.PlateCarree()
W = 10.7
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.default": "regular",
                     "font.size": 10, "pdf.fonttype": 42, "axes.linewidth": .65,
                     "xtick.major.width": .65, "ytick.major.width": .65})


def fields(*, include_pvalues=False):
    entries = json.loads((MODEL / "01_data_qc/grims_cache_index.json").read_text())["entries"]
    index = {(row["experiment"], row["year"]): row for row in entries}
    series = {}
    for case in ("CTRLNS", *previous):
        samples = []
        for year in climate.YEARS:
            record = index[case, year]
            assert record["status"] == "CREATED"
            with np.load(record["path"]) as data:
                meta = json.loads(str(data["metadata_json"]))
                assert (meta["experiment"], meta["year"]) == (case, year)
                for key, target in (("lat", lat), ("lon", lon), ("land", land)):
                    np.testing.assert_array_equal(data[key], target)
                jja = np.isin(data["months"], climate.JJA)
                np.testing.assert_array_equal(data["months"][jja], climate.JJA)
                assert meta["variables"]["huss"]["units"] == "kg kg-1"
                assert meta["variables"]["tas"]["units"] == "K"
                t = data["tas"][jja].astype(float)
                q = data["huss"][jja].astype(float) * 1000
                samples.append([t.mean(0), q.mean(0)])
        series[case] = np.asarray(samples)
    results = {}
    for case in previous:
        diff, p = climate.map_difference(series[case], series["CTRLNS"])
        np.testing.assert_allclose(diff, previous[case], atol=1e-9, rtol=0)
        for key, field in zip(("tas", "huss"), diff):
            mean = climate.area_mean(field, weights, ea)
            np.testing.assert_allclose(mean, float(summary[key, case]["difference"]), atol=1e-9)
        rgb = palette.bivariate_rgb(np.where(land, diff[0] / TM, np.nan),
                                    np.where(land, diff[1] / QM, np.nan), 1.)
        results[case] = (rgb, p) if include_pvalues else (rgb, land & (p[0] < .05) & (p[1] < .05))
    return results


def axes(fig, x, y, w, h, **kwargs):
    height = fig.get_figheight()
    return fig.add_axes([x/W, y/height, w/W, h/height], **kwargs)


def caption(fig, x, y, label, **kwargs):
    return fig.text(x/W, y/fig.get_figheight(), label, **kwargs)


def maps(fig, data, cases, letters, titles):
    for x, case, letter, title in zip((.60, 5.68), cases, letters, titles):
        w = 4.62
        ax = axes(fig, x, 2.52, w, w*53/108, projection=PR)
        rgb, stipple = data[case]
        pixels = ax.pcolormesh(lon, lat, rgb, shading="auto", transform=PR, rasterized=True)
        np.testing.assert_array_equal(pixels.get_array(), rgb)
        ax.set_extent([60, 168, 10, 63], crs=PR)
        ax.coastlines(resolution="50m", linewidth=.45, color="#303030")
        ax.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20], color="#282828", lw=.85,
                transform=PR, zorder=4)
        ax.scatter(lon2[stipple], lat2[stipple], s=2.2, linewidths=0, c="#171717",
                   transform=PR, zorder=5)
        ax.set_xticks([60, 90, 120, 150], crs=PR)
        ax.set_yticks([20, 40, 60], crs=PR)
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(length=2.8, labelsize=9, labelleft=x < 1)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=9)
        ax.set_title(letter, loc="left", fontsize=14, fontweight="bold", pad=9)


def key(fig):
    ax = axes(fig, .92, .78, 1.20, 1.20)
    # Use cell centers so all ten signed bins have the same width in the key.
    centers = (np.arange(10)+.5)/5-1
    tt, qq = np.meshgrid(centers, centers)
    ax.imshow(palette.bivariate_rgb(tt, qq, 1.), origin="lower", interpolation="nearest",
              extent=(-TM, TM, -QM, QM), aspect="auto")
    ax.axhline(0, c="#535353", lw=.65)
    ax.axvline(0, c="#535353", lw=.65)
    ax.set(xticks=[-TM, 0, TM], yticks=[-QM, 0, QM], xlabel=T, ylabel=Q)
    ax.tick_params(labelsize=8.5, length=2, pad=2)
    ax.set_xlabel(T, fontsize=9.5, labelpad=2)
    ax.set_ylabel(Q, fontsize=9.5, labelpad=2)


def forest(fig, rect, metric, cases, labels, title, letter, limits, ticks, show_values=False):
    ax = axes(fig, *rect)
    for y, case in enumerate(cases):
        proof.estimate(ax, summary, metric, case, y, letter)
        value = float(summary[metric, case]["difference"])
        if show_values:
            ax.text(1.03, y, f"{value:+.3f}", transform=ax.get_yaxis_transform(),
                    fontsize=9, color="#303030", va="center")
    ax.axvline(0, lw=.8, color="#9c9c9c", zorder=0)
    ax.set(xlim=limits, xticks=ticks, ylim=(len(cases)-.55, -.45),
           yticks=np.arange(len(cases)), yticklabels=labels)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#707070")
    ax.tick_params(axis="y", length=0, pad=7, labelsize=10)
    ax.tick_params(axis="x", length=3, pad=3, labelsize=9)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=11)
    caption(fig, rect[0]-.28, rect[1]+rect[3]+.12, letter,
            fontsize=13, fontweight="bold")


def regional_means(fig, cases, labels, letters):
    key(fig)
    forest(fig, (3.98, .90, 2.18, .76), "tas", cases, labels,
           "EA land mean " + T, letters[0], (-.21, .47), [-.2, 0, .2, .4], True)
    forest(fig, (7.44, .90, 2.18, .76), "huss", cases, ["", ""],
           "EA land mean " + Q, letters[1], (-.12, .32), [-.1, 0, .1, .2, .3], True)
    caption(fig, .60, .13,
            "JJA 2015-2034 means relative to CTL. Map dots mark cells with "
            "$p<0.05$ for both variables in separate tests. Bars show 95% CIs. "
            "Filled circles mark $p<0.05$.", fontsize=8.3, color="#3e3e3e")


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{suffix}", dpi=190 if suffix=="png" else 270,
                    facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    data = fields()
    fig = plt.figure(figsize=(W, 5.28))
    cases = ("CO2", "BCSO2")
    maps(fig, data, cases, "ab", [r"Increased CO$_2$ · fixed SST",
                                  r"BC + SO$_2$ reductions · fixed SST"])
    regional_means(fig, cases, [r"Increased CO$_2$", r"BC + SO$_2$ reductions"], "cd")
    save(fig, "fig03_joint_response")

    fig = plt.figure(figsize=(W, 7.54))
    cases = ("BCSO2", "BC", "SO2")
    forest(fig, (1.93, 5.78, 3.17, 1.13), "huss", cases,
           [r"BC + SO$_2$ reductions", "BC reduction", r"SO$_2$ reduction"], "EA land mean " + Q, "a",
           (-.16, .25), [-.1, 0, .1, .2])
    forest(fig, (6.65, 5.78, 3.40, 1.13), "hfls", cases, ["", "", ""],
           "EA land mean " + LH, "b", (-2.65, 3.6), [-2, 0, 2])
    cases = ("BCSO2", "BCSO2_SST")
    maps(fig, data, cases, "cd", [r"BC + SO$_2$ reductions · fixed SST",
                                  r"BC + SO$_2$ reductions · prescribed $\Delta$SST"])
    regional_means(fig, cases, ["Fixed SST", r"Prescribed $\Delta$SST"], "ef")
    save(fig, "fig05_joint_response")
    print("Both figures match the archived grid fields and regional means.")

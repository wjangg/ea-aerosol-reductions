"""Approved presentation revisions from canonical CSVs and existing map caches.

Run with /home/ginseng15/.conda/envs/p3.11_cpu/bin/python make_revision_plots.py.
Defaults to thermodynamics and response_context; select other figures with --plots.
Writes only the deck assets and local validation records; no analysis outputs.
"""
from pathlib import Path
import argparse
import csv
from decimal import Decimal
import json
import os
import re
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-deck-revision-mpl")
sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from scipy.stats import linregress

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SUB = HERE.parent
OUT = ROOT / "latex_ppt/figures/research_summary_20260907"
OUT.mkdir(parents=True, exist_ok=True)
INK = "#182333"
COLORS = ["#397D78", "#71818A", "#C9CECD", "#27343A"]
CASE_COLORS = {"X05NS": "#000000", "X05NC05NS": "#2CA02C",
    "X05NC05SSTNS": "#1E90FF", "BCX05NS": "#000000",
    "SO2X05NS": "#DC143C", "X05SSTNS": "#243B53"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 12,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white", "figure.facecolor": "white"})
CHECKS = {}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            assert box.x0 >= -1 and box.y0 >= -1, (stem, text.get_text(), box)
            assert box.x1 <= fig.bbox.x1 + 1 and box.y1 <= fig.bbox.y1 + 1, (stem, text.get_text(), box)
    for text in fig.texts:
        for ax in fig.axes:
            for label in [ax.xaxis.label, ax.yaxis.label, ax.title]:
                if label.get_visible() and label.get_text():
                    assert not text.get_window_extent(renderer).overlaps(label.get_window_extent(renderer)), (stem, text.get_text(), label.get_text())
    assert all(not line.get_visible() for ax in fig.axes
               for line in ax.get_xgridlines() + ax.get_ygridlines()), stem
    CHECKS.setdefault("layout", {})[stem] = {
        "visible_text_count": sum(t.get_visible() and bool(t.get_text()) for t in fig.findobj(Text)),
        "all_text_within_canvas": True, "no_gridlines": True}
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=220)
    plt.close(fig)


def thermodynamics():
    rows = read_csv(ROOT / "ANALYSIS/part1_compound/moisture_circ_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
    fig.subplots_adjust(left=.12, right=.98, bottom=.29, top=.83, wspace=.16)
    checked = []
    for ax, period, name in zip(axes, ["1999–2011", "2011–2023"], ["P1", "P2"]):
        row = next(r for r in rows if r["metric"] == "EAland_cc_trend_era5" + name)
        terms = [Decimal(v) for v in re.search(
            r"th ([+-][0-9.]+) rh ([+-][0-9.]+) res ([+-][0-9.]+)", row["note"]).groups()]
        total = Decimal(re.search(r"dq/q([+-][0-9.]+)", row["value"]).group(1))
        assert sum(terms) == total
        bar_labels = []
        for x, term in enumerate(terms):
            rect = ax.bar(x, float(term), width=.62, color=COLORS[x],
                          edgecolor=COLORS[1] if x == 2 else "none", linewidth=.7, zorder=3)[0]
            np.testing.assert_array_equal([rect.get_y(), rect.get_height()], [0, float(term)])
            positive = term > 0
            inside = positive and 0 < total - term < Decimal(".1")
            bar_labels.append(ax.annotate(f"{term:+.3f}", (x, float(term)),
                        xytext=(0, -5 if inside else 6 if positive else -8), textcoords="offset points",
                        ha="center", va="bottom" if positive and not inside else "top", fontsize=11,
                        color="white" if inside else INK, weight="bold" if x == 2 else "normal"))
        total_line = ax.axhline(float(total), color=COLORS[3], lw=1.1, zorder=4)
        np.testing.assert_array_equal(total_line.get_ydata(), [float(total)] * 2)
        total_label = ax.annotate(f"Total = {total:+.3f}", (.97, float(total)),
                    xycoords=ax.get_yaxis_transform(), xytext=(0, 5 if total > 0 else -5), textcoords="offset points",
                    ha="right", va="bottom" if total > 0 else "top", fontsize=10.5, fontstyle="italic")
        ax.axhline(0, color="#687487", lw=.7, alpha=.4)
        ax.set(title=period, ylim=(-.51, .45), xlim=(-.55, 2.55),
               yticks=[-.4, -.2, 0, .2, .4],
               xticks=range(3), xticklabels=["Temperature\nterm", "RH\nterm", "Residual"])
        ax.tick_params(axis="x", length=0, labelsize=10.5, pad=8)
        fig.canvas.draw()
        label_box = total_label.get_window_extent(fig.canvas.get_renderer())
        line_y = ax.transData.transform((0, float(total)))[1]
        assert label_box.y0 > line_y + 2 or label_box.y1 < line_y - 2
        assert all(not label_box.overlaps(t.get_window_extent(fig.canvas.get_renderer())) for t in bar_labels)
        assert len(ax.patches) == len(ax.get_xticks()) == 3
        assert total_line.get_marker() == "None"
        checked.append(dict(period=period, metric=row["metric"],
            terms=[float(v) for v in terms], total=float(total),
            bar_baselines=[0, 0, 0], total_reference_y=float(total),
            total_marker=total_line.get_marker(), total_label_italic=True,
            total_label_clear_of_line=True, x_categories=3,
            temperature_share_of_net_pct=float(terms[0] / total * 100),
            artist_max_error=0.0, colors=COLORS))
    axes[0].set_ylabel(r"Relative $q_{2m}$ trend (% yr$^{-1}$)")
    assert axes[0].get_ylim() == axes[1].get_ylim()
    share = checked[1]["temperature_share_of_net_pct"]
    fig.text(.5, .035, f"2011–2023: temperature term = {share:.0f}% of net trend · JJA · East Asian land",
             ha="center", fontsize=10)
    save(fig, "observed_thermodynamics_trend")
    CHECKS["trend_decomposition"] = checked


def moisture_series():
    source = SUB / "moisture_review"
    rows = read_csv(source / "moisture_jja_timeseries.csv")
    trend_rows = read_csv(source / "moisture_jja_trends.csv")
    years = np.array([int(r["year"]) for r in rows])
    assert np.array_equal(years, np.arange(1999, 2024))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5))
    fig.subplots_adjust(left=.115, right=.965, bottom=.29, top=.84, wspace=.37)
    checks = []
    for ax, key, title in zip(axes, ["ep", "conv"], [r"$E-P$", r"MFC ($-\nabla\cdot\mathbf{Q}$)"]):
        values = np.array([float(r[key+"_mm_day"]) for r in rows])
        line, = ax.plot(years, values, color="#414852", marker="o", lw=1.1, ms=3.2)
        np.testing.assert_array_equal(line.get_ydata(), values)
        for period, color, linestyle in zip([(1999, 2011), (2011, 2023)], COLORS[:2], ["--", "-"]):
            k = (years >= period[0]) & (years <= period[1])
            fit = linregress(years[k], values[k])
            row = next(r for r in trend_rows if r["variable"] == key and int(r["start"]) == period[0])
            assert k.sum() == int(row["n"]) == 13
            np.testing.assert_allclose([fit.slope, fit.pvalue, values[k].mean()],
                [float(row["slope_mm_day_yr"]), float(row["p_two_sided"]), float(row["mean_mm_day"])], atol=1e-12)
            x = np.array(period)
            ax.plot(x, fit.intercept+fit.slope*x, color=color, ls=linestyle, lw=2)
            checks.append(dict(variable=key, period=list(period), n=int(k.sum()),
                               slope=float(fit.slope), p=float(fit.pvalue)))
        ax.set(title=title, xlabel="Year", ylabel=r"mm day$^{-1}$",
               xlim=(1998.5, 2023.5), xticks=[1999, 2005, 2011, 2017, 2023])
        ax.tick_params(axis="x", labelsize=10)
    fig.legend(handles=[Line2D([], [], color="#414852", marker="o", ms=3.2, lw=1.1),
                        Line2D([], [], color=COLORS[0], ls="--", lw=2),
                        Line2D([], [], color=COLORS[1], lw=2)],
               labels=["Annual JJA mean", "1999–2011 trend", "2011–2023 trend"],
               loc="lower center", bbox_to_anchor=(.5, .045), ncol=3,
               frameon=False, fontsize=10.3, columnspacing=1.4, handlelength=2)
    save(fig, "moisture_supply_main")
    CHECKS["moisture_trends"] = checks


def response_context():
    rows = read_csv(SUB / "response_comparison/response_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
    fig.subplots_adjust(left=.265, right=.985, top=.86, bottom=.16, wspace=.21)
    positions = np.array([7.9, 6.45, 4.9, 3.9, 2.9, 1.9, .9])
    colors = {"ERA5": "#414852", "MMM": "#397D78", **CASE_COLORS}
    labels = ["ERA5 (total change)", "RAMIP (EA aerosols)", "eaX05", "eaX05nc05",
              "eaX05nc05sst", "BC × 0.5", "SO₂ × 0.5"]
    checks = []
    for ax, var, title, lim, ticks in zip(axes, ["t2m", "q2m"],
            [r"$T_{2m}$", r"$q_{2m}$"], [(-.25, .70), (-.13, .48)],
            [[-.2, 0, .2, .4, .6], [-.1, 0, .1, .2, .3, .4]]):
        values = [r for r in rows if r["variable"] == var]
        assert len(values) == 7
        for lo, hi, color in [(7.25, 8.5, "#F1F2F2"), (5.8, 7.1, "#EDF4F2"), (.35, 5.45, "#F3F5F4")]:
            ax.axhspan(lo, hi, color=color, zorder=0)
        ax.axvline(0, color="#687487", lw=.9, zorder=1)
        for y, row in zip(positions, values):
            mean, half, p = [float(row[k]) for k in ("delta", "ci95_half", "pvalue")]
            significant = p < .05
            assert significant == (row["significant"] == "True") == (abs(mean) > half)
            assert lim[0] < mean-half < mean+half < lim[1]
            color = colors[row["case"]]
            artist = ax.errorbar(mean, y, xerr=half, fmt="o", color=color,
                markerfacecolor=color if significant else "white",
                markersize=7, markeredgewidth=1.4, elinewidth=1.5, capsize=3, zorder=3)
            np.testing.assert_array_equal(artist.lines[0].get_xdata(), [mean])
            np.testing.assert_array_equal(artist.lines[2][0].get_segments()[0][:, 0], [mean-half, mean+half])
            assert matplotlib.colors.to_hex(artist.lines[0].get_color()) == color.lower()
            checks.append(dict(variable=var, case=row["case"], delta=mean,
                ci95_low=mean-half, ci95_high=mean+half, significant=significant,
                color=color, pvalue=p, comparison=row["comparison"],
                uncertainty=row["uncertainty"], artist_max_error=0.0))
        ax.set(title=title, xlim=lim, ylim=(.25, 8.6), xticks=ticks, yticks=positions,
            xlabel=r"$\Delta T_{2m}$ (K)" if var == "t2m" else r"$\Delta q_{2m}$ (g kg$^{-1}$)")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticklabels(labels)
    assert not fig.legends
    save(fig, "response_context_deck")
    assert len(checks) == 14
    CHECKS["response_context"] = checks


def moisture_maps():
    import cartopy.crs as ccrs
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    import xarray as xr
    sys.path.insert(0, str(ROOT / "ANALYSIS/part1_compound"))
    import stagem_common as sc
    assert sc.EA_BOX == (20., 53., 95., 133.)
    assert (sc.P1, sc.P2) == ((1999, 2011), (2011, 2023))
    timeseries = read_csv(SUB / "moisture_review/moisture_jja_timeseries.csv")
    fig = plt.figure(figsize=(8.5, 5.1))
    fig.subplots_adjust(left=.075, right=.94, bottom=.18, top=.91, hspace=.33, wspace=.18)
    pr = ccrs.PlateCarree()
    checks = []
    for ir, key in enumerate(["ep", "conv"]):
        path = Path(sc.ERA5_CACHE) / ("cache_ep_era5.npz" if key == "ep" else "cache_m1_era5.npz")
        with np.load(path) as data:
            years, lat, lon = data["years"], data["lat"], data["lon"]
            field = data["E"]-data["P"] if key == "ep" else -data["viwvd"]*86400.
        assert np.array_equal(years, np.arange(1980, 2024))
        iy, ix = (lat >= 20) & (lat <= 53), (lon >= 95) & (lon <= 133)
        with xr.open_dataset("/metdata3/ginseng15/ERA5.landseamask.nc") as ds:
            land = ds.lsm.squeeze().sel(latitude=xr.DataArray(lat[iy], dims="y"),
                longitude=xr.DataArray(lon[ix], dims="x"), method="nearest").values > .5
        assert land.shape == (133, 153) and int(land.sum()) == 15834
        series = sc.ea_box_mean(np.where(land[None], field[:, iy, :][:, :, ix], np.nan), lat[iy], lon[ix])
        expected = np.array([float(r[key+"_mm_day"]) for r in timeseries])
        error = float(np.max(np.abs(series[years >= 1999]-expected)))
        assert error < 1e-7
        # Same 4x4 block averaging, period OLS, significance mask and color scale
        # as fig_part1_mfc_ep.py. Map fields retain both land and ocean.
        coarse = sc.coarsen(field, 4)
        lat_c, lon_c = sc.coarsen_coord(lat, 4), sc.coarsen_coord(lon, 4)
        for ic, period in enumerate((sc.P1, sc.P2)):
            beta, p = sc.period_beta(years, coarse, period)
            ax = fig.add_subplot(2, 2, 2*ir+ic+1, projection=ccrs.PlateCarree(central_longitude=130))
            cf = ax.contourf(lon_c, lat_c, beta, levels=np.arange(-.3, .301, .05),
                cmap="BrBG", extend="both", transform=pr)
            yy, xx = np.meshgrid(lat_c, lon_c, indexing="ij")
            significant = p < .05
            ax.plot(xx[significant][::2], yy[significant][::2], ".", color="k", ms=.6,
                    alpha=.55, transform=pr, zorder=5)
            ax.set_extent([60, 200, -15, 60], crs=pr)
            ax.coastlines(linewidth=.6)
            sc.draw_ea_box(ax)
            ax.set_xticks([60, 90, 120, 150, 180], crs=pr)
            ax.set_yticks([0, 20, 40, 60], crs=pr)
            ax.xaxis.set_major_formatter(LongitudeFormatter())
            ax.yaxis.set_major_formatter(LatitudeFormatter())
            ax.tick_params(labelsize=9.5, labelleft=ic == 0)
            label = r"$E-P$" if key == "ep" else "MFC"
            ax.set_title(f"{label} · {period[0]}–{period[1]}", fontsize=12, pad=6)
            checks.append(dict(variable=key, period=list(period), land_cells=int(land.sum()),
                land_series_max_error=error, coarsen_factor=4, map_includes_ocean=True))
    cax = fig.add_axes([.27, .108, .49, .022])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=[-.3, -.15, 0, .15, .3])
    cb.set_label(r"Trend (mm day$^{-1}$ yr$^{-1}$)", fontsize=11, labelpad=3)
    cb.ax.tick_params(labelsize=10)
    save(fig, "moisture_maps_deck")
    CHECKS["moisture_maps"] = checks


if __name__ == "__main__":
    available = {f.__name__: f for f in (thermodynamics, response_context, moisture_series, moisture_maps)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots", nargs="+", choices=available,
                        default=["thermodynamics", "response_context"])
    selected = parser.parse_args().plots
    for name in selected:
        available[name]()
    CHECKS["generated"] = selected
    (HERE / "revision_plot_validation.json").write_text(json.dumps(CHECKS, indent=2)+"\n")
    print(f"PASS: {', '.join(selected)}; numerical artists checked; no grids or labels outside canvas.")

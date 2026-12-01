"""Render only the immutable, audited summary snapshot beside this script."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
CASES = ("BCSO2", "CO2", "BC", "SO2")
COLORS = dict(BCSO2="#000000", CO2="#E69F00", BC="#1E90FF", SO2="#DC143C")
LABELS = [r"$\Delta$(BC+SO$_2$)", r"$\Delta$(CO$_2$)", r"$\Delta$(BC)", r"$\Delta$(SO$_2$)$^\dagger$"]
TERM_COLORS = ["#397d78", "#71818a", "#c9cecd"]
NAMES = ("a1_means", "a1_trends", "a2_dre", "a3_sw", "a3_sensitivity",
         "a4_era5_periods", "a4_era5_change", "a4_grims")
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 17, "axes.labelsize": 17, "axes.titlesize": 18,
    "axes.titleweight": "bold", "axes.titlepad": 15,
    "axes.linewidth": .8, "xtick.labelsize": 15, "ytick.labelsize": 16,
    "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def a1_point(data, model, metric, key):
    s = data["a1"]["summaries"][model][metric][key]
    scale = 10 if "beta" in key else 1
    mean, sd = s["mean"] * scale, s["sd"] * scale
    return dict(mean=mean, low=mean-sd, high=mean+sd, uncertainty="SD",
                filled=not key.startswith("delta") or s["p"] < .1,
                model=model, metric=metric, statistic=key)


def radiation_points(data, section, metric, method="welch"):
    result = []
    for case in CASES:
        rows = [r for r in data[section] if r["metric"] == metric and
                (r["contrast"] == case+"-CTRLNS" if section == "a2" else r["experiment"] == case)]
        assert len(rows) == 1
        row = rows[0]
        lo, hi = ("ci95_low", "ci95_high") if method == "welch" else (method+"_low", method+"_high")
        low, high = float(row[lo]), float(row[hi])
        result.append(dict(case=case, metric=metric, mean=float(row["difference"]),
                           low=low, high=high, filled=low > 0 or high < 0,
                           uncertainty="Welch 95% CI" if method == "welch" else method+" 95% interval"))
    return result


def era5_values(data, index):
    row = data["a4"]["era5"][index]
    return [float(row[k]) for k in ("temperature", "relative_humidity", "residual", "total")]


def style(ax, letter, title, horizontal=True):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_title(title, color="black", loc="center")
    ax.text(-.08, 1.04, letter, transform=ax.transAxes, weight="bold", fontsize=18)
    if horizontal:
        ax.axvline(0, color="#999999", lw=.9, zorder=0)
        ax.grid(axis="x", color="#E8E8E8", lw=.6)
    else:
        ax.axhline(0, color="#999999", lw=.9, zorder=0)
    ax.set_axisbelow(True)


def point(ax, row, y, color, records, axis, marker="o", linestyle="-"):
    identity = f"point-{axis}-{len(records)}"
    obj = ax.errorbar(row["mean"], y,
                      xerr=[[row["mean"]-row["low"]], [row["high"]-row["mean"]]],
                      fmt=marker, color=color, mfc=color if row["filled"] else "white",
                      mec=color, ms=8, mew=1.5, elinewidth=1.5, capsize=3, zorder=3)
    obj.lines[0].set_gid(identity)
    for collection in obj.lines[2]:
        collection.set_linestyle(linestyle)
    records.append(dict(row, id=identity, axis=axis, y=y))


def padded_limits(ax, records, axis):
    rows = [r for r in records if r["axis"] == axis]
    low = min([0.] + [r["low"] for r in rows])
    high = max([0.] + [r["high"] for r in rows])
    pad = (high-low) * .10
    ax.set_xlim(low-pad, high+pad)


def make_figure(data, name):
    records = []
    if name in ("a1_means", "a1_trends"):
        mean_plot = name == "a1_means"
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5 if mean_plot else 3.7))
        models = data["a1"]["models"] + ["MMM"] if mean_plot else ["MMM"]
        keys = ["delta_mu"] if mean_plot else ["beta_control", "beta_case"]
        colors = {"delta_mu": "#B34E42", "delta_beta": "#B34E42",
                  "beta_control": "#76828B", "beta_case": "#277E9F"}
        for j, (ax, metric) in enumerate(zip(axes, ("t", "q"))):
            for i, model in enumerate(models):
                for k, key in enumerate(keys):
                    row = a1_point(data, model, metric, key)
                    point(ax, row, i if mean_plot else k, colors[key], records, j,
                          marker="D" if model == "MMM" else "o")
            style(ax, "ab"[j], "Temperature" if metric == "t" else "Specific humidity")
            labels = models if mean_plot else ["SSP370", "SSP370-eas126aer"]
            ax.set_yticks(range(len(labels)), labels=labels if j == 0 else [""]*len(labels))
            ax.tick_params(axis="y", labelsize=14)
            ax.set_ylim(len(labels)-.4, -.6)
            if mean_plot:
                ax.axhspan(8.5, 9.5, color="#F0F3F4", zorder=0)
            unit = "K" if metric == "t" else r"g kg$^{-1}$"
            ax.set_xlabel((r"$\Delta\mu$ ("+unit+")") if mean_plot else
                          "Trend ("+unit+r" decade$^{-1}$)")
            padded_limits(ax, records, j)
        fig.subplots_adjust(left=.23, right=.99, bottom=.19, top=.84, wspace=.22)
    elif name in ("a2_dre", "a3_sw", "a3_sensitivity"):
        section = "a2" if name == "a2_dre" else "a3"
        metrics = ["irf_toa", "irf_sfc", "atmabs"] if section == "a2" else ["all", "clear", "cre"]
        titles = ["TOA ΔDRE", "Surface ΔDRE", "Δ aerosol SW\nabsorption"] if section == "a2" else [
            "All-sky", "Clear-sky", "Cloud radiative effect"]
        sensitivity = name == "a3_sensitivity"
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
        methods = ["welch", "mbb3", "mbb5"] if sensitivity else ["welch"]
        offsets = [-.22, 0, .22] if sensitivity else [0]
        for j, (ax, metric, title) in enumerate(zip(axes, metrics, titles)):
            for method, offset in zip(methods, offsets):
                for i, row in enumerate(radiation_points(data, section, metric, method)):
                    point(ax, row, i+offset, COLORS[row["case"]], records, j,
                          marker={"welch": "o", "mbb3": "s", "mbb5": "^"}[method],
                          linestyle={"welch": "-", "mbb3": "--", "mbb5": ":"}[method])
            style(ax, "abc"[j], title)
            ax.set_yticks(range(4), labels=LABELS if j == 0 else [""]*4)
            ax.set_ylim(3.55, -.65)
            ax.axhline(1.5, color="#CCCCCC", lw=.7, ls="--")
            ax.set_xlabel(r"Change (W m$^{-2}$)")
            padded_limits(ax, records, j)
        # All/clear/CRE are additive: keep a common visual scale.
        if section == "a3":
            low = min(ax.get_xlim()[0] for ax in axes)
            high = max(ax.get_xlim()[1] for ax in axes)
            for ax in axes:
                ax.set_xlim(low, high)
        if sensitivity:
            fig.legend(handles=[Line2D([], [], color="black", marker=m, ls=s, label=l)
                                for m, s, l in [("o", "-", "Welch"), ("s", "--", "MBB 3 years"),
                                                ("^", ":", "MBB 5 years")]],
                       loc="lower center", ncol=3, frameon=False, fontsize=14,
                       bbox_to_anchor=(.57, -.01))
        fig.subplots_adjust(left=.16, right=.985, bottom=.26 if sensitivity else .20,
                            top=.77 if section == "a2" else .82, wspace=.18)
    elif name in ("a4_era5_periods", "a4_era5_change"):
        indices = [0, 1] if name == "a4_era5_periods" else [2]
        fig, axes = plt.subplots(1, len(indices), figsize=(11.8, 4.0), squeeze=False)
        for j, (ax, index) in enumerate(zip(axes[0], indices)):
            values = era5_values(data, index)
            bars = ax.bar(range(3), values[:3], color=TERM_COLORS, width=.6,
                          edgecolor="black", linewidth=.6)
            for i, (bar, value) in enumerate(zip(bars, values)):
                identity = f"bar-{j}-{i}"
                bar.set_gid(identity)
                records.append(dict(id=identity, axis=j, value=value, kind="bar"))
                inside = value > 0 and 0 < values[3]-value < .12
                ax.annotate(f"{value:+.3f}", (i, value),
                            xytext=(0, -7 if inside else 7 if value >= 0 else -8),
                            textcoords="offset points", ha="center",
                            va="bottom" if value >= 0 and not inside else "top", fontsize=17)
            ax.axhline(values[3], color="#27343a", ls="--", lw=1.7)
            ax.text(2.5, values[3]+.016, f"Total {values[3]:+.3f}", ha="right", fontsize=15)
            ax.set_xlim(-.55, 2.65)
            ax.set_xticks(range(3), ["Temperature", "RH", "Residual"])
            ax.set_ylim((-.52, .46) if len(indices) == 2 else (-.04, .69))
            title = ("P1: 1999–2011" if index == 0 else
                     "P2: 2011–2023" if index == 1 else "P2 minus P1")
            style(ax, "ab"[j] if len(indices) == 2 else "a", title, horizontal=False)
            ax.set_ylabel(r"Normalized trend (% yr$^{-1}$)" if len(indices) == 2 else
                          r"Difference (% yr$^{-1}$)")
            records.append(dict(axis=j, kind="total", value=values[3]))
        fig.subplots_adjust(left=.10, right=.985, bottom=.20, top=.81, wspace=.35)
    elif name == "a4_grims":
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.7))
        for j, (ax, case) in enumerate(zip(axes, ("BCSO2", "CO2"))):
            row = next(r for r in data["a4"]["grims"] if r["experiment"] == case)
            for i, term in enumerate(("temperature", "pressure", "relative_humidity", "total")):
                value = row[term]
                # Degenerate interval records identify means-only markers, not uncertainty.
                record = dict(mean=value, low=value, high=value, filled=True,
                              uncertainty="none", case=case, statistic=term)
                point(ax, record, i, COLORS[case], records, j, marker="D" if term == "total" else "o")
                ax.annotate(f"{value:+.3f}", (value, i), xytext=(7, 6),
                            textcoords="offset points", fontsize=16)
            style(ax, "ab"[j], "BC+SO$_2$ reduction" if j == 0 else "CO$_2$ perturbation")
            ax.set_yticks(range(4), ["Temperature", "Pressure", "RH", "Total"] if j == 0 else [""]*4)
            ax.set_ylim(3.65, -.7)
            ax.axhspan(2.5, 3.55, color="#F0F3F4", zorder=0)
            ax.set_xlim(-.085, .225)
            ax.set_xlabel(r"Mean-state contribution (g kg$^{-1}$)")
        fig.subplots_adjust(left=.16, right=.985, bottom=.23, top=.80, wspace=.22)
    else:
        raise ValueError(name)
    return fig, records


def a1_table(data, metric):
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Period mean} & \multicolumn{3}{c}{Trend} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"Model & SSP370 & \shortstack{SSP370-\\eas126aer} & Difference & SSP370 & \shortstack{SSP370-\\eas126aer} & Difference \\",
             r"\midrule"]
    for model in data["a1"]["models"] + ["MMM"]:
        entries = []
        for key in ("mu_control", "mu_case", "delta_mu", "beta_control", "beta_case", "delta_beta"):
            row = data["a1"]["summaries"][model][metric][key]
            scale = 10 if "beta" in key else 1
            value = f'{row["mean"]*scale:.3f}'+r"\pm"+f'{row["sd"]*scale:.3f}'
            if key.startswith("delta") and row["p"] < .1:
                value += r"^{*}"
            entries.append("$"+value+"$")
        if model == "MMM":
            lines.append(r"\midrule")
        lines.append(model+" & "+" & ".join(entries)+r" \\")
    return "\n".join(lines+[r"\bottomrule", r"\end{tabular}"])+"\n"


def grims_table(data):
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Experiment $-$ CTL & Temperature & Pressure & RH & Residual & Total \\",
             r"\midrule"]
    for row in data["a4"]["grims"]:
        label = {"BCSO2": r"BC+SO$_2$", "CO2": r"CO$_2$", "BC": "BC",
                 "SO2": r"SO$_2^\dagger$"}[row["experiment"]]
        vals = [f'${row[k]:+.4f}$' for k in ("temperature", "pressure", "relative_humidity")]
        vals += [r"$<3\times10^{-18}$", f'${row["total"]:+.4f}$']
        lines.append(label+" & "+" & ".join(vals)+r" \\")
    return "\n".join(lines+[r"\bottomrule", r"\end{tabular}"])+"\n"


def main():
    data = json.loads((HERE / "data.json").read_text())
    record = {}
    for name in NAMES:
        fig, values = make_figure(data, name)
        fig.savefig(HERE / (name+".pdf"), facecolor="white")
        fig.savefig(HERE / (name+".png"), dpi=180, facecolor="white")
        record[name] = values
        plt.close(fig)
    for metric in ("t", "q"):
        (HERE / f"a1_table_{metric}.tex").write_text(a1_table(data, metric))
    (HERE / "a4_grims_table.tex").write_text(grims_table(data))
    (HERE / "plotted_values.json").write_text(json.dumps(record, indent=2)+"\n")
    print(f"Rendered {len(NAMES)} vector figures and 3 complete tables.")


if __name__ == "__main__":
    main()

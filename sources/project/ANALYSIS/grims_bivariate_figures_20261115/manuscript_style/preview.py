"""Use the manuscript's map/key style and response intervals for the two local proofs."""
import argparse
from pathlib import Path
import sys

from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import render as source

plt, np, proof = source.plt, source.np, source.proof
T, Q = source.TM, source.QM
COLORS, LABELS = proof.COLORS, proof.LABELS


def hatch_responses(ax, mesh, pvalues):
    corners = mesh.get_coordinates()
    a, b = corners[:-1, :-1], corners[1:, 1:]
    west, south = np.minimum(a, b).transpose(2, 0, 1)
    east, north = np.maximum(a, b).transpose(2, 0, 1)
    xmin, xmax, ymin, ymax = ax.get_extent(source.PR)
    visible = source.land & (east > xmin) & (west < xmax) & (north > ymin) & (south < ymax)
    for pvalue, start_y, end_y in [(pvalues[0], south, north), (pvalues[1], north, south)]:
        mask = visible & (pvalue < .05)
        starts = np.column_stack((west[mask], start_y[mask]))
        ends = np.column_stack((east[mask], end_y[mask]))
        lines = LineCollection(np.stack((starts, ends), axis=1), colors="#262626",
                               linewidths=.48, alpha=.80, capstyle="butt", zorder=1.4,
                               transform=source.PR)
        ax.add_collection(lines, autolim=False)


def map_panel(fig, rect, case, p, letter, left=True, directional_hatching=False):
    t, q = source.previous[case]
    rgb = source.palette.bivariate_rgb(np.where(source.land, t/T, np.nan),
                                       np.where(source.land, q/Q, np.nan), 1.)
    ax = fig.add_axes(rect, projection=source.PR)
    mesh = ax.pcolormesh(source.lon, source.lat, rgb, transform=source.PR,
                         rasterized=True, shading="auto")
    np.testing.assert_array_equal(mesh.get_array(), rgb)
    ax.set_extent([60, 168, 10, 63], crs=source.PR)
    if directional_hatching:
        hatch_responses(ax, mesh, p)
    else:
        dots = source.land & (p[0] < .05) & (p[1] < .05)
        ax.scatter(source.lon2[dots], source.lat2[dots], s=1.35, c="black", alpha=.65,
                   linewidths=0, transform=source.PR, zorder=3)
    ax.coastlines(linewidth=.55)
    if left:
        ax.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20],
                transform=source.PR, color="black", lw=.85)
    ax.set_xticks([60, 90, 120, 150], crs=source.PR)
    ax.set_yticks([20, 40, 60], crs=source.PR)
    ax.xaxis.set_major_formatter(source.LongitudeFormatter())
    ax.yaxis.set_major_formatter(source.LatitudeFormatter())
    ax.tick_params(labelsize=10, length=2.5, labelleft=left)
    proof.panel(ax, letter, LABELS[case], offset=-.075)
    ax.title.set_color(COLORS[case])
    return ax


def matrix(ax):
    # Bounds are in geographical fractions as in Fig. 2c, clear of the EA box.
    key = ax.inset_axes([.817, .16, .146, .146*108/53])
    centers = (np.arange(10)+.5)/5-1
    x, y = np.meshgrid(centers, centers)
    key.imshow(source.palette.bivariate_rgb(x, y, 1.), origin="lower", aspect="auto",
               interpolation="nearest", extent=[-T,T,-Q,Q])
    for v in np.linspace(-1, 1, 11)[1:-1]:
        key.axvline(v*T, c="black", lw=.52 if abs(v)<1.e-6 else .26, alpha=.70)
        key.axhline(v*Q, c="black", lw=.52 if abs(v)<1.e-6 else .26, alpha=.70)
    for i, j, s in [(-1, 1, "Cool\nHumid"), (1, 1, "Hot\nHumid"),
                    (-1,-1, "Cool\nDry"), (1,-1, "Hot\nDry")]:
        key.text(i*T/2, j*Q/2, s, ha="center", va="center", weight="bold",
                 fontsize=5.6, linespacing=.91, family="Nimbus Sans")
    key.set(xticks=[-T,0,T], yticks=[-Q,0,Q])
    for axis in (key.xaxis, key.yaxis):
        axis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    key.tick_params(length=1.6, pad=1, labelsize=5.8)
    key.set_xlabel("[K]", fontsize=7, labelpad=.5)
    key.set_ylabel(r"[g kg$^{-1}$]", fontsize=7, labelpad=.2)
    return key


def mean_insets(ax):
    # The two original one-dimensional intervals retain their own variable and unit.
    for x, metric, symbol, lim, ticks in [
            (.714, "tas", r"$T_{2m}$ [K]", (-.17,.41), [0,.3]),
            (.861, "huss", r"$q_{2m}$ [g kg$^{-1}$]", (-.085,.33), [0,.25])]:
        ins = ax.inset_axes([x,.170,.119,.175])
        for i, case in enumerate(("CO2","BCSO2")):
            proof.estimate(ins, source.summary, metric, case, i, "fig3b", compact=True)
        ins.axvline(0, color=".6", lw=.5)
        ins.set(xlim=lim, ylim=(1.48,-.48), xticks=ticks, yticks=[])
        ins.set_xlabel(symbol, fontsize=6.6, labelpad=.6)
        ins.tick_params(axis="x", labelsize=6.3, length=1.8, pad=1)
        ins.xaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val:g}"))
        ins.spines[["top","left","right"]].set_visible(False)
        ins.spines["bottom"].set_linewidth(.55)
    ax.text(.848, .354, "EA land mean", transform=ax.transAxes, color="black",
            ha="center", va="bottom", fontsize=7.0)


def circle_key(case):
    return Line2D([],[], color=COLORS[case], lw=1.4, marker="o", ms=5.2, label=LABELS[case])


def phase_plot(ax):
    # Fig. 2d quadrant coloring with separate 95% interval estimates on each axis.
    xmin, xmax, ymin, ymax = -.18,.50,-.10,.275
    for x0, x1, y0, y1, color in [(0,xmax,0,ymax,"red"), (xmin,0,0,ymax,"lightseagreen"),
                                   (xmin,0,ymin,0,"blue"), (0,xmax,ymin,0,"darkgoldenrod")]:
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fc=color,alpha=.135,lw=0))
    ax.axhline(0, color="black", lw=.65)
    ax.axvline(0, color="black", lw=.65)
    cases = ("BCSO2","BCSO2_SST")
    points = []
    for i, case in enumerate(cases):
        rows = [source.summary[k,case] for k in ("tas","huss")]
        m = np.array([float(r["difference"]) for r in rows])
        lo = np.array([float(r["ci95_low"]) for r in rows])
        hi = np.array([float(r["ci95_high"]) for r in rows])
        assert xmin < lo[0] < m[0] < hi[0] < xmax and ymin < lo[1] < m[1] < hi[1] < ymax
        err = ax.errorbar(*m, xerr=[[m[0]-lo[0]],[hi[0]-m[0]]],
                          yerr=[[m[1]-lo[1]],[hi[1]-m[1]]], fmt="none",
                          capsize=3.0, elinewidth=2.3 if i==0 else 1.0,
                          ecolor=COLORS[case], capthick=1.0, zorder=3+i)
        np.testing.assert_allclose(err.lines[2][0].get_segments()[0][:,0], [lo[0],hi[0]])
        np.testing.assert_allclose(err.lines[2][1].get_segments()[0][:,1], [lo[1],hi[1]])
        points.append(m)
    for case,m in zip(cases,points):
        ax.plot(*m, marker="o", mec=COLORS[case], mfc="white", ms=5.8, mew=1.4, zorder=6)
    ax.set(xlim=(xmin,xmax), ylim=(ymin,ymax), xticks=[0,.2,.4], yticks=[0,.1,.2])
    ax.set_xlabel(r"$\Delta T_{2m}$ [K]", labelpad=3)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(r"$\Delta q_{2m}$ [g kg$^{-1}$]", labelpad=5)
    ax.tick_params(labelsize=9,length=2.5)
    proof.panel(ax, "d", "EA land mean", offset=-.115)


def save(fig, name):
    for ext,dpi in (("png",210),("pdf",260)):
        fig.savefig(HERE / f"{name}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=.075)
    plt.close(fig)


def main(pvals):
    with plt.rc_context(proof.RC):
        fig = plt.figure(figsize=(11.1,3.15))
        for case,x,label in [("CO2",.058,"a"),("BCSO2",.548,"b")]:
            ax = map_panel(fig,[x,.15,.427,.748],case,pvals[case],label,left=label=="a")
            if label=="a":
                matrix(ax)
            else:
                mean_insets(ax)
        save(fig,"fig03")

        fig = plt.figure(figsize=(10.8,5.86))
        cases = ("BCSO2","BC","SO2")
        for x,metric,letter,title in [(.105,"huss","a",r"$\mathbf{q_{2m}}$"),(.600,"hfls","b","Latent heat")]:
            ax = fig.add_axes([x,.76,.354,.168])
            proof.response_panel(ax,source.summary,(metric,),("",),cases,letter,title,figure="fig5")
        fig.legend(handles=[circle_key(c) for c in cases],loc="center",bbox_to_anchor=(.525,.626),
                   ncol=3,frameon=False,fontsize=10,columnspacing=2.,handlelength=2)
        ax = map_panel(fig,[.068,.108,.470,.428],"BCSO2_SST",pvals["BCSO2_SST"],"c")
        matrix(ax)
        mean = fig.add_axes([.679,.108,.225,.426])
        phase_plot(mean)
        handles = [Line2D([],[],color=COLORS[c],marker="o", mfc="white",mec=COLORS[c],
                          lw=1.3,ms=4.8,label=LABELS[c]) for c in ("BCSO2","BCSO2_SST")]
        mean.legend(handles=handles, loc="upper left",fontsize=7.5,handlelength=1.15,
                    frameon=False,borderpad=.18,labelspacing=.35)
        save(fig,"fig05")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pvalues",type=Path,help="Previously computed Welch p-value fields")
    args=parser.parse_args()
    if args.pvalues:
        with np.load(args.pvalues) as data:
            main(dict(data))
    else:
        main({case:p for case,(_,p) in source.fields(include_pvalues=True).items()})

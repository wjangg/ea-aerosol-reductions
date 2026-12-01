"""GRIMs manuscript layout discussion with one regional estimate per map."""
import argparse
from pathlib import Path

import matplotlib.patheffects as effects
from matplotlib.ticker import FuncFormatter
import preview as p

np, plt, proof, src = p.np, p.plt, p.proof, p.source
CASES = ("BCSO2", "BC", "SO2")


def matrix_axes(parent, rect):
    # The matrix and the interval share physical axes. Keep the matrix over the Pacific.
    left, bottom, width, height = rect
    key = parent.inset_axes(rect)
    inside = ((src.lon2 >= 60+108*left) & (src.lon2 <= 60+108*(left+width))
              & (src.lat2 >= 10+53*bottom) & (src.lat2 <= 10+53*(bottom+height)))
    assert not np.any(src.land & inside)
    centers = (np.arange(10)+.5)/5-1
    xx, yy = np.meshgrid(centers, centers)
    key.imshow(src.palette.bivariate_rgb(xx, yy, 1.), origin="lower", aspect="auto",
               interpolation="nearest", extent=[-p.T, p.T, -p.Q, p.Q])
    for edge in np.linspace(-1, 1, 11)[1:-1]:
        zero = abs(edge) < 1e-8
        key.axvline(edge*p.T, color="black", lw=.60 if zero else .25, alpha=.9 if zero else .35)
        key.axhline(edge*p.Q, color="black", lw=.60 if zero else .25, alpha=.9 if zero else .35)
    for x,y,label in [(-1,1,"Cool\nHumid"),(1,1,"Hot\nHumid"),
                      (-1,-1,"Cool\nDry"),(1,-1,"Hot\nDry")]:
        key.text(x*p.T*.66, y*p.Q*.77, label, ha="center", va="center", fontsize=5.4,
                 family="Nimbus Sans", weight="bold", linespacing=.87)
    key.set(xticks=[-p.T,0,p.T], yticks=[-p.Q,0,p.Q])
    for axis in (key.xaxis,key.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda val,_: f"{val:g}"))
    key.tick_params(length=1.6, pad=1, labelsize=6.4)
    key.set_xlabel(r"$\Delta T_{2m}$ [K]", fontsize=7.3, labelpad=.5)
    key.set_ylabel(r"$\Delta q_{2m}$ [g kg$^{-1}$]", fontsize=7.3, labelpad=.5)
    return key


def mean_on_key(parent, *cases, experiment_symbols=False, outlined=(), bounds=None):
    key = matrix_axes(parent, bounds if bounds is not None else [.800, .118, .175, .175*108/53])
    for case in cases:
        rows = [src.summary[k,case] for k in ("tas","huss")]
        mean,lo,hi = (np.array([float(r[k]) for r in rows])
                      for k in ("difference","ci95_low","ci95_high"))
        assert np.all(lo > [-p.T,-p.Q]) and np.all(hi < [p.T,p.Q])
        color = p.COLORS[case] if experiment_symbols else "black"
        width = 1.55 if experiment_symbols and case=="CO2" else 1.15
        if case in outlined:
            key.errorbar(*mean, xerr=[[mean[0]-lo[0]],[hi[0]-mean[0]]],
                         yerr=[[mean[1]-lo[1]],[hi[1]-mean[1]]],
                         fmt="none", ecolor="white", elinewidth=width+.7, capsize=2.4,
                         capthick=1.7, zorder=5)
        e = key.errorbar(*mean, xerr=[[mean[0]-lo[0]],[hi[0]-mean[0]]],
                         yerr=[[mean[1]-lo[1]],[hi[1]-mean[1]]],
                         fmt="none", ecolor=color, elinewidth=width, capsize=2.1,
                         capthick=1.0, zorder=6)
        if not experiment_symbols:
            for artist in (*e.lines[1], *e.lines[2]):
                artist.set_path_effects([effects.withStroke(linewidth=2.2, foreground="white")])
        for k,seg in enumerate(e.lines[2]):
            np.testing.assert_allclose(seg.get_segments()[0][:,k],[lo[k],hi[k]])
        marker = "^" if experiment_symbols and case!="CO2" else "o"
        if case in outlined:
            marker = "o"
            key.plot(*mean, marker=marker, ls="none", mfc=color, mec="white",
                     mew=1.4, ms=4.5, zorder=7.9)
        key.plot(*mean, marker=marker, linestyle="none", mfc=p.COLORS[case],
                 mec=color if experiment_symbols else "white", mew=.65, ms=4.5, zorder=8)
    if not experiment_symbols:
        key.set_title("EA land mean", fontsize=7.3, pad=2)
    return key


def response(fig, rect, metric, panel, title, offset=-.1):
    ax = fig.add_axes(rect)
    proof.response_panel(ax,src.summary,(metric,),("",),CASES,panel,title,figure="fig5")
    ax.texts[-1].set_x(offset)


def species_key(fig, xy, fontsize):
    fig.legend(handles=[p.circle_key(c) for c in CASES], loc="center",bbox_to_anchor=xy,ncol=3,
               frameon=False, fontsize=fontsize, columnspacing=1.0, handlelength=1.25)


def render(pvalues, shared_matrix=False):
    with plt.rc_context(proof.RC):
        fig = plt.figure(figsize=(11.1,3.15))
        for case,x,letter in [("CO2",.058,"a"),("BCSO2",.548,"b")]:
            ax = p.map_panel(fig,[x,.15,.427,.748],case,pvalues[case],letter,left=letter=="a")
            if not shared_matrix:
                mean_on_key(ax,case)
            elif letter=="a":
                mean_on_key(ax,"CO2","BCSO2",experiment_symbols=True)
        p.save(fig,"fig03_shared_matrix" if shared_matrix else "fig03_cross")

        fig = plt.figure(figsize=(11.1,4.12))
        response(fig,[.057,.658,.26,.188],"huss","a",r"$\mathbf{q_{2m}}$")
        response(fig,[.057,.105,.26,.188],"hfls","b","Latent heat")
        species_key(fig,(.187,.488),8)
        ax = p.map_panel(fig,[.394,.105,.58,.765],"BCSO2_SST",pvalues["BCSO2_SST"],"c")
        mean_on_key(ax,"BCSO2_SST",experiment_symbols=shared_matrix)
        p.save(fig,"fig05_single_matrix" if shared_matrix else "fig05_cross_stacked")
        if shared_matrix:
            return

        fig = plt.figure(figsize=(11.1,3.24))
        response(fig,[.032,.39,.182,.30],"huss","a",r"$\mathbf{q_{2m}}$")
        response(fig,[.266,.39,.182,.30],"hfls","b","Latent heat")
        species_key(fig,(.238,.148),8.2)
        ax = p.map_panel(fig,[.532,.115,.447,.80],"BCSO2_SST",pvalues["BCSO2_SST"],"c")
        mean_on_key(ax,"BCSO2_SST")
        p.save(fig,"fig05_cross_three_columns")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pvalues",type=Path)
    parser.add_argument("--shared-matrix",action="store_true")
    args=parser.parse_args()
    if args.pvalues:
        with np.load(args.pvalues) as archive:
            render(dict(archive),args.shared_matrix)
    else:
        render({case:values for case,(_,values) in src.fields(include_pvalues=True).items()},
               args.shared_matrix)

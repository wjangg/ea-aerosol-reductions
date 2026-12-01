"""Two same-width manuscript proofs with a shared physical size for the matrix."""
import argparse
from pathlib import Path

import cross_preview as cross

p, src, np, plt = cross.p, cross.src, cross.np, cross.plt
CASES = (*cross.CASES, "BCSO2_SST")
PAGE_WIDTH = 11.1
LEFT, RIGHT = .60, 10.95
FRAME = .75
KEY = .90


def rect(fig, x, y, w, h):
    return [x/fig.get_figwidth(), y/fig.get_figheight(), w/fig.get_figwidth(), h/fig.get_figheight()]


def heading(ax, letter, title, color="black"):
    fig = ax.figure
    pos = ax.get_position()
    y = pos.y1 + .105/fig.get_figheight()
    label = fig.text(pos.x0-.44/fig.get_figwidth(), y, letter, ha="left", va="baseline",
                     fontsize=14, fontweight="bold")
    fig.text((pos.x0+pos.x1)/2, y, title, ha="center", va="baseline",
             fontsize=13, fontweight="bold", color=color)
    return label


def frame(ax):
    for side in ax.spines.values():
        side.set_color("black")
        side.set_linewidth(FRAME)


def map_with_heading(fig, x, y, w, case, pvals, letter, left):
    h = w*53/108
    ax = p.map_panel(fig,rect(fig,x,y,w,h),case,pvals[case],letter,left=left)
    # Put map labels on the same physical baseline as the two summary panels.
    ax.texts[-1].remove()
    ax.set_title("")
    frame(ax)
    return ax, heading(ax,letter,p.LABELS[case],p.COLORS[case])


def matrix(ax, cases):
    w = ax.get_position().width * PAGE_WIDTH
    h = ax.get_position().height * ax.figure.get_figheight()
    key = cross.matrix_axes(ax,[1-(KEY+.13)/w, .305/h, KEY/w, KEY/h])
    frame(key)
    for label in key.texts:
        label.set_fontfamily(cross.proof.RC["font.family"])
    for case in cases:
        rows = [src.summary[metric,case] for metric in ("tas","huss")]
        mean,lo,hi = (np.array([float(r[col]) for r in rows])
                      for col in ("difference","ci95_low","ci95_high"))
        args = dict(xerr=[[mean[0]-lo[0]],[hi[0]-mean[0]]],
                    yerr=[[mean[1]-lo[1]],[hi[1]-mean[1]]], fmt="none")
        color = p.COLORS[case]
        # Use the same thin white outline on the two colored estimates. Black is legible directly.
        outlined = case in ("CO2","BCSO2_SST")
        if outlined:
            key.errorbar(*mean, **args, ecolor="white", elinewidth=2.05, capsize=2.40,
                         capthick=1.78, zorder=5)
        e = key.errorbar(*mean, **args, ecolor=color, elinewidth=1.13, capsize=2.0,
                         capthick=.85, zorder=6 if outlined else 4)
        for k,seg in enumerate(e.lines[2]):
            np.testing.assert_allclose(seg.get_segments()[0][:,k], [lo[k],hi[k]])
        key.plot(*mean, marker="^" if case=="BCSO2" else "o", ls="none", ms=5.2,
                 mfc=color, mec="white" if outlined else color, mew=.57, zorder=9)
    return key


def summary_panel(fig, bounds, metric, title, letter, ticks, *, equal_spacing=False):
    ax = fig.add_axes(rect(fig,*bounds))
    ys = np.linspace(0,3.40,len(CASES)) if equal_spacing else [0,1,2,3.40]
    for case,y in zip(CASES,ys):
        cross.proof.estimate(ax,src.summary,metric,case,y,"fig5"+letter)
    # Preserve the horizontal extent of the three-case panels so both proofs remain comparable.
    original = [src.summary[metric,c] for c in cross.CASES]
    lo = min(float(r["ci95_low"]) for r in original)
    hi = max(float(r["ci95_high"]) for r in original)
    margin = .12*(hi-lo)
    ax.set(xlim=(lo-margin,hi+margin), ylim=(3.84,-.44), xticks=ticks, yticks=[])
    for case in CASES:
        row = src.summary[metric,case]
        assert lo-margin <= float(row["ci95_low"]) < float(row["ci95_high"]) <= hi+margin
    ax.axvline(0,color=".6",lw=.7,zorder=0)
    ax.tick_params(length=2.5,labelsize=9.5,pad=2)
    ax.set_xlabel(r"g kg$^{-1}$" if metric=="huss" else r"W m$^{-2}$", fontsize=10,labelpad=1.7)
    frame(ax)
    return ax,heading(ax,letter,title)


def save(fig,name):
    # Same page width at the manuscript entry point preserves widths, strokes, and type sizes.
    for ext,dpi in (("png",210),("pdf",260)):
        fig.savefig(p.HERE/f"{name}.{ext}",dpi=dpi,facecolor="white",bbox_inches=None)


def render(pvals):
    with plt.rc_context(cross.proof.RC):
        w = (RIGHT-LEFT-.70)/2
        fig3 = plt.figure(figsize=(PAGE_WIDTH,.38+w*53/108+.37))
        m3a,l3a = map_with_heading(fig3,LEFT,.38,w,"CO2",pvals,"a",True)
        m3b,l3b = map_with_heading(fig3,RIGHT-w,.38,w,"BCSO2",pvals,"b",False)
        k3 = matrix(m3a,("BCSO2","CO2"))

        mapx = 4.47
        mapw = RIGHT-mapx
        bottom = .58
        top = bottom+mapw*53/108
        fig5 = plt.figure(figsize=(PAGE_WIDTH,top+.37))
        a,la = summary_panel(fig5,(LEFT,top-1.04,3.02,1.04),"huss",r"$\mathbf{q_{2m}}$","a",[-.1,0,.1,.2])
        b,lb = summary_panel(fig5,(LEFT,bottom,3.02,1.04),"hfls","Latent heat","b",[-1.5,0,1.5,3])
        m5,lc = map_with_heading(fig5,mapx,bottom,mapw,"BCSO2_SST",pvals,"c",True)
        k5 = matrix(m5,("BCSO2_SST",))
        # The legend reads across each row in the same order as the estimates.
        order = (CASES[0],CASES[2],CASES[1],CASES[3])
        legend = fig5.legend(handles=[p.circle_key(c) for c in order],ncol=2,loc="center",
                    bbox_to_anchor=((LEFT+3.02/2)/PAGE_WIDTH,2.00/fig5.get_figheight()),
                    frameon=False,fontsize=8.0,columnspacing=1.25,handlelength=1.6,
                    labelspacing=.3,borderaxespad=0)
        for fig,m,k in [(fig3,m3a,k3),(fig5,m5,k5)]:
            fig.canvas.draw()
            np.testing.assert_allclose([k.bbox.width,k.bbox.height],KEY*fig.dpi,atol=.02)
            assert m.bbox.fully_contains(*k.get_tightbbox(fig.canvas.get_renderer()).get_points()[0])
            assert m.bbox.fully_contains(*k.get_tightbbox(fig.canvas.get_renderer()).get_points()[1])
            np.testing.assert_allclose(k.get_xlim(),[-.5,.5])
            np.testing.assert_allclose(k.get_ylim(),[-.4,.4])
        np.testing.assert_allclose([m3a.bbox.y0, m3a.bbox.y1], [m3b.bbox.y0, m3b.bbox.y1])
        np.testing.assert_allclose([a.bbox.y1,b.bbox.y0,a.bbox.x0,a.bbox.x1],
                                   [m5.bbox.y1,m5.bbox.y0,b.bbox.x0,b.bbox.x1])
        np.testing.assert_allclose(l3a.get_position()[1],l3b.get_position()[1])
        np.testing.assert_allclose(la.get_position()[1],lc.get_position()[1])
        np.testing.assert_allclose(la.get_position()[0],lb.get_position()[0])
        renderer = fig5.canvas.get_renderer()
        free_lower = lb.get_window_extent(renderer).y1
        free_upper = a.get_tightbbox(renderer).y0
        legend.set_bbox_to_anchor(((LEFT+3.02/2)/PAGE_WIDTH,
                                   (free_lower+free_upper)/(2*fig5.bbox.height)))
        assert lb.get_window_extent(renderer).y1 < legend.get_window_extent(renderer).y0
        assert legend.get_window_extent(renderer).y1 < a.get_tightbbox(renderer).y0
        save(fig3,"fig03_aligned")
        save(fig5,"fig05_aligned")
        plt.close(fig3)
        plt.close(fig5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pvalues",type=Path)
    args = parser.parse_args()
    if args.pvalues:
        with np.load(args.pvalues) as cached:
            render(dict(cached))
    else:
        render({case:pval for case,(_,pval) in src.fields(include_pvalues=True).items()})

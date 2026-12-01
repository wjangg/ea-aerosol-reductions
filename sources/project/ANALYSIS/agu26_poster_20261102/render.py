"""AGU26 three-question poster study, rendered from the manuscript's data."""
import csv
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-agu26-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
from cartopy.io import shapereader
import numpy as np

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
OV = ANALYSIS / "discussion_overview_20261028"
spec = importlib.util.spec_from_file_location("agu_overview", OV / "render.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
MODEL = base.MODEL
INK, MUTED, TEAL, LINE = "#102d36", "#485f65", "#006a68", "#c1cec9"
CO2, BOTH, BC, SO2 = "#a96818", "#183a43", "#1874a9", "#b53a50"
SIGN = ["#cb6454", "#d5ad5e", "#59a49a", "#8579ac"]
SIGN_LABELS = ["Warmer, moister", "Warmer, drier", "Cooler, moister", "Cooler, drier"]
COAST = list(shapereader.Reader(base.coast_path).geometries())
PLATE = ccrs.PlateCarree()
FONT = 44 * 72 / 1000
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.default": "regular",
                     "font.size": 8*FONT, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42, "axes.unicode_minus": True})


def axes(fig, x, y, w, h, **kw):
    return fig.add_axes([x/1000, 1-(y+h)/1000, w/1000, h/1000], **kw)


def txt(fig, x, y, value, size=10, *, color=INK, weight="normal", ha="left"):
    return fig.text(x/1000, 1-y/1000, value, fontsize=size*FONT, color=color,
                    fontweight=weight, va="top", ha=ha, linespacing=1.12)


def rule(fig, y, x=26, end=974, color=LINE):
    fig.add_artist(Line2D([x/1000, end/1000], [1-y/1000]*2,
                          transform=fig.transFigure, color=color, lw=1.5))


def question(fig, n, y, question_text, answer):
    txt(fig, 26, y+1, f"0{n}", 14.5, weight="bold", color=TEAL)
    txt(fig, 63, y, question_text, 17.4, weight="bold")
    txt(fig, 63, y+25, answer, 10.4, color=TEAL)


def setup_axis(ax, direction="both"):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE)
        ax.spines[side].set_linewidth(1.4)
    ax.tick_params(labelsize=7.4*FONT, length=4, pad=4, width=1.2)
    if direction == "x":
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)


def get_fields():
    obs_path = OV / "global_globe/era5_global_physical_trends.npz"
    ram_path = ANALYSIS / "physical_units_figures_20261021/fig2/physical_fields.npz"
    ram_info = json.loads((ram_path.parent / "verification.json").read_text())
    assert base.sha(obs_path) == json.loads((obs_path.parent/"era5_global_validation.json").read_text())["output_sha256"]
    assert base.sha(ram_path) in ram_info["outputs_sha256"].values()
    with np.load(obs_path) as a:
        assert tuple(a["period"]) == (2011, 2023)
        obs = (a["latitude"], a["longitude"], a["t"], a["q"], a["land"])
    with np.load(ram_path) as a:
        ram = (a["latitude"], a["longitude"], a["temperature_K_decade"],
               a["humidity_gkg_decade"], a["land"])
    reg = json.loads((ANALYSIS/"feedback_followup_20261019/A1/results.json").read_text())
    points = np.array([[reg["summaries"][m][v]["delta_beta"]["mean"]*10 for v in ("t","q")]
                       for m in reg["models"]])
    assert points.shape == (9, 2) and ((points > 0).all(axis=1)).sum() == 7
    np.testing.assert_allclose(points.mean(axis=0), [.100, .058], atol=.0005)
    path = OV / "plot_fields.npz"
    assert base.sha(path) == json.loads((OV/"data_validation.json").read_text())["plot_fields_sha256"]
    with np.load(path) as a:
        grims = {key: a[key] for key in ("lat", "lon", "land", "t", "p_t", "q", "p_q", "toa", "p_toa")}
    # Apply the paper's equal-month JJA weighting to the two fields needed for CO2.
    index = json.loads((MODEL/"01_data_qc/grims_cache_index.json").read_text())
    annual = {}
    for case in ("CO2", "CTRLNS"):
        rows = sorted((r for r in index["entries"] if r["experiment"] == case), key=lambda r:r["year"])
        assert [r["year"] for r in rows] == list(range(2015,2035))
        arr = {"tas": [], "huss": []}
        for row in rows:
            assert row["status"] == "CREATED"
            with np.load(row["path"]) as a:
                assert int(a["year"]) == row["year"]
                meta = json.loads(str(a["metadata_json"]))
                assert meta["experiment"] == case and meta["variables"]["huss"]["units"] == "kg kg-1"
                np.testing.assert_array_equal(a["lat"],grims["lat"])
                np.testing.assert_array_equal(a["lon"],grims["lon"])
                use = np.isin(a["months"], [6,7,8])
                assert use.sum() == 3
                for key in arr:
                    raw = a[key][use].astype(float) * (1000 if key=="huss" else 1)
                    arr[key].append(raw.mean(axis=0))
        annual[case] = {key:np.stack(val) for key,val in arr.items()}
    for short,key in (("t","tas"), ("q","huss")):
        grims["co2_"+short], grims["p_co2_"+short] = base.chem.map_difference(
            annual["CO2"][key], annual["CTRLNS"][key])
    rad = MODEL / "02_chem_radiation/absorption_radiation_jja.npz"
    assert base.sha(rad) == json.loads(rad.with_name("absorption_radiation_manifest.json").read_text())["cache_sha256"]
    with np.load(rad) as a:
        np.testing.assert_array_equal(a["years"], np.arange(2015,2035))
        grims["sfc"], grims["p_sfc"] = base.chem.map_difference(a["BCSO2_irf_sfc"],a["CTRLNS_irf_sfc"])
    rows = base.summary_rows()
    mask = grims["land"].astype(bool) & (grims["lat"][:,None]>=20) & (grims["lat"][:,None]<=53) & (grims["lon"]>=95) & (grims["lon"]<=133)
    assert mask.sum() == 274
    weights = np.broadcast_to(np.cos(np.radians(grims["lat"]))[:,None],mask.shape)[mask]
    for field, key, case in [("co2_t","tas","CO2"), ("co2_q","huss","CO2"),
                             ("t","tas","BCSO2"), ("q","huss","BCSO2"),
                             ("toa","irf_toa","BCSO2"), ("sfc","irf_sfc","BCSO2")]:
        m = np.average(grims[field][mask],weights=weights)
        np.testing.assert_allclose(m,float(rows[key,case+"-CTRLNS"]["difference"]),atol=1e-6,rtol=0)
    return obs, ram, points, grims, rows


def globe(fig, rect, data, polar=False):
    lat, lon, t, q, land = data
    proj = ccrs.Orthographic(central_longitude=115,central_latitude=90) if polar else ccrs.NearsidePerspective(
        central_longitude=115, central_latitude=45, satellite_height=2_400_000)
    ax = axes(fig,*rect,projection=proj)
    ax.set_global()
    ax.set_facecolor("#eef3f2")
    n = 700
    x0,x1 = proj.x_limits
    y0,y1 = proj.y_limits
    xx,yy=np.meshgrid(x0+(np.arange(n)+.5)*(x1-x0)/n,y0+(np.arange(n)+.5)*(y1-y0)/n)
    ll=PLATE.transform_points(proj,xx,yy)
    visible=np.isfinite(ll[...,0]) & (ll[...,1]>=-1e-5)
    lam=np.where(visible,ll[...,0]%360,0)
    phi=np.where(visible,ll[...,1],0)
    ii=np.rint((lam-lon[0])/(lon[1]-lon[0])).astype(int)%len(lon)
    jj=np.clip(np.rint((phi-lat[0])/(lat[1]-lat[0])).astype(int),0,len(lat)-1)
    ok=visible & land[jj,ii].astype(bool) & np.isfinite(t[jj,ii]) & np.isfinite(q[jj,ii])
    category=np.where(t[jj,ii]>=0,0,2) + (q[jj,ii]<0).astype(int)
    rgb=np.tile(to_rgb("#eef3f2"),(n,n,1))
    palette=np.array([to_rgb(c) for c in SIGN])
    rgb[ok]=palette[category[ok]]
    # Use a subtle land tint for coordinates with missing paired trends.
    missing=visible & land[jj,ii].astype(bool) & ~ok
    rgb[missing]=to_rgb("#e0e4df")
    ax.imshow(np.dstack((rgb,visible)),extent=(x0,x1,y0,y1),origin="lower",interpolation="nearest")
    ax.add_geometries(COAST,PLATE,facecolor="none",edgecolor="#405355",lw=1.1)
    ax.gridlines(xlocs=np.arange(-180,181,30),ylocs=np.arange(0,91,30),color="#667b79",linewidth=.8,alpha=.50,linestyle=":")
    elon=np.r_[np.linspace(95,133,40),np.full(40,133),np.linspace(133,95,40),np.full(40,95),95]
    elat=np.r_[np.full(40,20),np.linspace(20,53,40),np.full(40,53),np.linspace(53,20,40),20]
    ax.plot(elon,elat,transform=PLATE,color=INK,lw=3)
    ax.spines["geo"].set_edgecolor("#6e8586")
    ax.spines["geo"].set_linewidth(1.7)
    assert visible.any() and phi[visible].min() >= -.001
    return ax


def sign_key(fig, y):
    x=26
    txt(fig,x,y,"Land trend signs",8.4,weight="bold")
    for name,c,dx in zip(SIGN_LABELS,SIGN,[0,123,235,353]):
        x=152+dx
        fig.add_artist(Rectangle((x/1000,1-(y+8)/1000),.010,.007,transform=fig.transFigure,fc=c,ec="none"))
        txt(fig,x+14,y,name,8.2)
    txt(fig,974,y,"Box = East Asia (20-53°N, 95-133°E)",8.2,ha="right",color=MUTED)


def aod_trace(fig):
    aa=axes(fig,267,310,186,40)
    records = base.read_rows(ANALYSIS/"aod_land_sensitivity_20261021/annual_aod.csv")
    records = [r for r in records if r["dataset"]=="MODIS" and r["mask"]=="land"]
    yr=np.array([int(r["year"]) for r in records]); val=np.array([float(r["aod"]) for r in records])
    np.testing.assert_array_equal(yr,np.arange(2005,2024))
    co = [r for r in base.read_rows(ANALYSIS/"input_validation_baseline/tables/co2_timeseries.csv")
          if r["source"]=="NOAA" and 2005<=int(r["year"])<=2023]
    np.testing.assert_array_equal(yr,[int(r["year"]) for r in co])
    aa.axvspan(2011,2023,fc="#f4e7c6",lw=0)
    aa.plot(yr,val,color="#187aaa",lw=3.8)
    aa.set(xticks=[2005,2011,2023],yticks=[.2,.3,.4],xlim=(2004.7,2023.3),ylim=(.2,.45))
    setup_axis(aa)
    other=aa.twinx()
    other.plot(yr,[float(r["mean"]) for r in co],color=INK,lw=2.8)
    other.set(ylim=(375,425),yticks=[380,400,420])
    other.tick_params(axis="y",labelsize=7.1*FONT,length=4,pad=4)
    for sp in other.spines.values(): sp.set_visible(False)


def model_scatter(fig,points):
    ax=axes(fig,769,298,182,56)
    ax.axvline(0,color=MUTED,lw=1.3)
    ax.axhline(0,color=MUTED,lw=1.3)
    ax.scatter(*points.T,s=150,color=TEAL,zorder=3)
    ax.scatter(*points.mean(axis=0),s=200,facecolor="white",edgecolor=INK,lw=2.8,marker="D",zorder=4)
    setup_axis(ax)
    ax.set_xlabel("Temperature (K per decade)",fontsize=7.6*FONT,labelpad=3)
    ax.set_ylabel("Specific humidity\n(g kg⁻¹ per decade)",fontsize=7.4*FONT,labelpad=3)
    ax.set_xticks([0,.1,.2])
    ax.set_yticks([0,.1])


def map_panel(fig, rect, grims, key, levels, cmap, tilt=0, land_only=False):
    x,y,w,h=rect
    ax=axes(fig,*rect)
    ax.set(xlim=(0,w),ylim=(0,h))
    ax.axis("off")
    field=grims[key]
    if land_only: field=np.where(grims["land"],field,np.nan)
    mesh=base.map_plane(ax,(0,0,w-tilt,h,tilt,0),grims["lat"],grims["lon"],field,
                        cmap=cmap,levels=levels,p=grims["p_"+key],ea_box=True)
    for line in ax.lines: line.set_linewidth(1.8 if line.get_zorder()==6 else 1.1)
    for patch in ax.patches:
        if not patch.get_fill(): patch.set_linewidth(1.7)
    for coll in ax.collections:
        if isinstance(coll,matplotlib.collections.PathCollection):coll.set_sizes([5.0])
    return mesh


def bar(fig, rect, mesh, ticks):
    cb=fig.colorbar(mesh,cax=axes(fig,*rect),orientation="horizontal",ticks=ticks,
                    extend="both",extendfrac=.04)
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=7.5*FONT,length=4,width=1.,pad=3)
    cb.outline.set_linewidth(1.0)


def interval(ax, rows, metric, case, y, color, marker="o", sizes=17):
    row=rows[metric,case+"-CTRLNS"]
    m,lo,hi=[float(row[k]) for k in ("difference","ci95_low","ci95_high")]
    err=ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt=marker,ms=sizes,color=color,
                    mfc=color,markeredgewidth=1.7,elinewidth=3.6,capsize=6,capthick=2.4,zorder=3)
    np.testing.assert_allclose(err.lines[2][0].get_segments()[0][:,0], [lo,hi], atol=1e-13)
    return m


def forest_axes(fig, rect, limits, ticks):
    ax=axes(fig,*rect)
    ax.set(xlim=limits,xticks=ticks)
    setup_axis(ax,"x")
    ax.axvline(0,color=MUTED,lw=1.9,zorder=0)
    ax.grid(axis="x",lw=.8,color="#d7e0dc",zorder=0)
    return ax


def q2(fig,grims,rows):
    question(fig,2,411,"Do aerosol cuts still warm and moisten land with SST held fixed?",
             "Both higher CO₂ and combined aerosol cuts give positive East Asian land-mean estimates.")
    txt(fig,204,464,"Higher CO₂ (400 to 419 ppm)",10.2,weight="bold",color=CO2,ha="center")
    txt(fig,480,464,"BC + SO₂ cuts",10.2,weight="bold",color=BOTH,ha="center")
    txt(fig,755,464,"East Asian land means · 95% CI",10.2,weight="bold",ha="center")
    for y,short,metric,name,unit in [(488,"t","tas","Temperature","K"),(581,"q","huss","Specific\nhumidity","g kg⁻¹")]:
        _,_,cm,levels,ticks,_=base.r.ROWS[metric]
        cmap=base.r.BUBR if cm=="BuBr" else plt.get_cmap(cm)
        txt(fig,26,y+12,name,10.3,weight="bold")
        txt(fig,26,y+41,unit,8.6,color=MUTED)
        for x,key in [(106,"co2_"+short),(382,short)]:
            mesh=map_panel(fig,(x,y,204,76),grims,key,levels,cmap,land_only=True)
        bar(fig,(31,y+58,52,4),mesh,[ticks[0],0,ticks[-1]])
        limits=(-.16,.40) if short=="t" else (-.08,.32)
        axis_ticks=[-.1,0,.1,.2,.3] if short=="t" else [0,.1,.2,.3]
        ax=forest_axes(fig,(696,y+3,243,54),limits,axis_ticks)
        ax.set_ylim(-.6,1.6)
        ax.set_yticks([1,0],["CO₂","BC + SO₂"])
        for case,yy,c in [("CO2",1,CO2),("BCSO2",0,BOTH)]:
            interval(ax,rows,metric,case,yy,c)
    txt(fig,26,675,"GRIMs-CCM · 20 JJA means (2015-2034), each experiment relative to control. Map dots mark p < 0.05.",8.1,color=MUTED)
    rule(fig,694)


def q3(fig,grims,rows):
    question(fig,3,706,"Do higher CO₂ and aerosol cuts produce the same surface energy response?",
             "Combined aerosol cuts increase surface shortwave absorption more than higher CO₂ does.")
    txt(fig,26,758,"Combined-cut ΔDRE",10.5,weight="bold")
    txt(fig,371,758,"Separate and combined cuts",10.5,weight="bold")
    txt(fig,699,758,"Net surface SW absorption",10.5,weight="bold")
    txt(fig,26,775,"Aerosol shortwave direct radiative effect",7.9,color=MUTED)
    txt(fig,371,775,"EA land-mean ΔDRE (W m⁻²)",7.9,color=MUTED)
    txt(fig,699,775,"EA land-mean response (W m⁻²)",7.9,color=MUTED)
    for y,key,limit,name in [(798,"toa",1,"TOA"),(874,"sfc",4,"Surface")]:
        txt(fig,26,y+17,name,9.2,weight="bold")
        mesh=map_panel(fig,(75,y,206,60),grims,key,np.linspace(-limit,limit+0.,21),
                       plt.get_cmap("twilight_shifted"),tilt=12)
        cb=fig.colorbar(mesh,cax=axes(fig,290,y+6,4,47),orientation="vertical",ticks=[-limit,0,limit],extend="both")
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=7.3*FONT,pad=3,length=4,width=1)
        cb.outline.set_linewidth(1)
    txt(fig,283,790,"W m⁻²",7.0,color=MUTED)
    # The two map boundaries match the TOA and surface groups on the regional plot.
    ax=forest_axes(fig,(412,810,228,106),(-1.,1.8),[-1,0,1])
    ax.set_ylim(-.45,1.45)
    ax.set_yticks([1,0],["TOA","Surface"])
    for key,ctr in [("irf_toa",1.),("irf_sfc",0.)]:
        for case,dy,color,mark in [("BC",.20,BC,"o"),("SO2",0,SO2,"s"),("BCSO2",-.20,BOTH,"D")]:
            interval(ax,rows,key,case,ctr+dy,color,mark,14)
    for x,name,c,mark in [(388,"BC",BC,"o"),(446,"SO₂",SO2,"s"),(512,"Combined",BOTH,"D")]:
        fig.add_artist(Line2D([x/1000],[1-.945],transform=fig.transFigure,marker=mark,color=c,ms=13,lw=0))
        txt(fig,x+8,940,name,8.1)
    ax=forest_axes(fig,(765,815,184,57),(-2.6,5.2),[-2,0,2,4])
    ax.set_ylim(-.6,1.6)
    ax.set_yticks([1,0],["CO₂","BC + SO₂"])
    for case,yy,c in [("CO2",1,CO2),("BCSO2",0,BOTH)]:
        m=interval(ax,rows,"swnet",case,yy,c)
        ax.annotate(f"{m:+.2f}", (m, yy), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5*FONT, color=c)
    txt(fig,700,899,"Less BC weakens atmospheric absorption.\nLess sulfate weakens scattering. Both cuts\nbrighten the surface on average.",9.6)
    txt(fig,26,962,"BC emissions cut by 30%, SO₂ by 60%. Whiskers show 95% confidence intervals across 20 annual JJA means. SW flux is positive downward.",7.9,color=MUTED)


def poster(fields):
    obs,ram,points,grims,rows=fields
    fig=plt.figure(figsize=(44,44),dpi=32,facecolor="white")
    txt(fig,26,23,"AGU26    /    SAN FRANCISCO",9.2,weight="bold",color=TEAL)
    txt(fig,25,40,"Aerosol reductions reinforce summer warming and\nmoistening in East Asia under rising carbon dioxide",29.0,weight="bold")
    txt(fig,27,112,"Wooseok Jang¹    Jueun Lee²    Jin-Ho Yoon¹",10.8,weight="bold")
    txt(fig,974,111,"¹ Gwangju Institute of Science and Technology     ² Korea Advanced Institute of Science and Technology",8.0,ha="right",color=MUTED)
    rule(fig,133,color=TEAL)
    question(fig,1,144,"Do aerosol reductions add to East Asian summer warming and moistening?",
             "AOD declined as East Asia warmed and moistened. RAMIP tests aerosol cuts under a common greenhouse-gas pathway.")
    txt(fig,26,192,"Observed land trends",11.3,weight="bold")
    txt(fig,26,209,"ERA5   /   2011-2023",8.3,color=MUTED)
    txt(fig,519,192,"Response to aerosol cuts",11.3,weight="bold")
    txt(fig,519,209,"RAMIP   /   2035-2049",8.3,color=MUTED)
    globe(fig,(29,222,157,157),obs)
    globe(fig,(519,222,157,157),ram)
    txt(fig,207,223,"63%",27.5,weight="bold",color=TEAL)
    txt(fig,209,259,"of EA land grid cells warmed\nand moistened in 2011-2023.",9.6)
    txt(fig,244,291,"AOD",8.5,weight="bold",color="#187aaa")
    txt(fig,465,291,"CO₂ (ppm)",8.5,ha="right",color=INK)
    aod_trace(fig)
    txt(fig,255,366,"MODIS EA land AOD · NOAA global CO₂",7.6,color=MUTED)
    txt(fig,696,223,"7 of 9",27.5,weight="bold",color=TEAL)
    txt(fig,699,259,"models show added warming and\nmoistening over East Asian land.",9.6)
    model_scatter(fig,points)
    txt(fig,732,379,"Each dot is one model · diamond is the mean",7.6,color=MUTED)
    sign_key(fig,390)
    rule(fig,405)
    q2(fig,grims,rows)
    q3(fig,grims,rows)
    # Keep all visible text within the printed sheet.
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            bb=t.get_window_extent(renderer)
            if bb.width and bb.height:
                assert bb.x0 >= -1 and bb.x1<=fig.bbox.width+1 and bb.y0>=-1 and bb.y1<=fig.bbox.height+1, (t.get_text(),bb)
    for ext,dpi in [("png",58),("pdf",100)]:
        fig.savefig(HERE/f"AGU26_layout_v1.{ext}",dpi=dpi,facecolor="white")
    plt.close(fig)


def comparison(obs,ram):
    fig=plt.figure(figsize=(15,9),facecolor="white")
    def label(x,y,s,size,**kw):
        fig.text(x,y,s,fontsize=size,color=INK,va="top",**kw)
    label(.035,.968,"How much of the Northern Hemisphere should be visible?",24,weight="bold")
    label(.035,.908,"Same land trend signs and East Asian box in each column.",13)
    for x,heading,d in [(.24,"Observations",obs),(.56,"RAMIP response",ram)]:
        label(x+.13,.84,heading,16,ha="center",weight="bold")
        for y,polar in [(200,True),(560,False)]:
            globe(fig,(x*1000,y,260,315),d,polar=polar)
    label(.035,.73,"Full Northern\nHemisphere",16,weight="bold")
    label(.035,.65,"Pole-centred",13)
    label(.035,.38,"East Asia\nin focus",16,weight="bold")
    label(.035,.30,"Northern view\nused in the poster",13)
    for i,(c,s) in enumerate(zip(SIGN,SIGN_LABELS)):
        x=.18+i*.185
        fig.add_artist(Rectangle((x,.045),.015,.011,transform=fig.transFigure,fc=c))
        label(x+.022,.065,s,11.5)
    fig.savefig(HERE/"projection_comparison.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    fields=get_fields()
    poster(fields)
    comparison(fields[0],fields[1])
    print("PASS: manuscript means, intervals, map coordinates and RAMIP model count validated.")

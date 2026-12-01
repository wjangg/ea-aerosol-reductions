"""AGU poster proof with a north-only, East Asia-facing globe and manuscript Fig. 2d."""
import importlib.util
import io
from pathlib import Path
import subprocess

import render as original
from render import (HERE, ANALYSIS, PLATE, FONT, INK, MUTED, TEAL, axes, rule, txt,
                    np, plt, matplotlib, base)
from matplotlib.collections import LineCollection
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from PIL import Image

RAM_SCRIPT = Path('/home/ginseng15/task2/script-01/compound/analysis/step_R7sd_sanity_figure_q2m_derived.py')
spec=importlib.util.spec_from_file_location('agu_paper_ramip_palette', RAM_SCRIPT)
ramip_palette=importlib.util.module_from_spec(spec)
with plt.rc_context():
    spec.loader.exec_module(ramip_palette)
paper_dir = ANALYSIS/'manuscript_content_revision_20261028'
ram_f = ANALYSIS/'physical_units_figures_20261021/fig2/physical_fields.npz'
OBS_RANGE, RAM_RANGE = 1.5, .15
LAT0=np.radians(40)
LON0=115


def colour(t,q,is_ramip):
    # Use the same physical-to-colour transforms and functions as Fig. 1a,b and 2c.
    if is_ramip:
        return ramip_palette.bivariate_rgb(t/RAM_RANGE*.015,q/RAM_RANGE*.015,.015)[...,:3]
    return base.biv.bivariate_rgb(t/OBS_RANGE*.15,q/OBS_RANGE*.15,.15)


def forward(lon,lat):
    lat=np.radians(np.asarray(lat)); dl=np.radians(np.asarray(lon)-LON0)
    x=np.cos(lat)*np.sin(dl)
    y=np.cos(LAT0)*np.sin(lat)-np.sin(LAT0)*np.cos(lat)*np.cos(dl)
    front=np.sin(LAT0)*np.sin(lat)+np.cos(LAT0)*np.cos(lat)*np.cos(dl)
    return np.stack((np.where(front>=0,x,np.nan),np.where(front>=0,y,np.nan)),axis=-1)


def equator_boundary():
    # The northern half of the limb and the near-side equator together enclose the visible NH.
    theta=np.linspace(0,np.pi,721)
    rim=np.column_stack([np.cos(theta),np.sin(theta)])
    equator=forward(np.linspace(LON0-90,LON0+90,721),np.zeros(721))
    path=np.vstack([rim,equator,rim[0]])
    assert np.isfinite(path).all()
    return MplPath(path, closed=True)


def coastline_paths():
    parts=[]
    for g in original.COAST:
        for line in getattr(g,'geoms',[g]):
            v=np.asarray(line.coords)
            if v[:,1].max()<0:continue
            xy=forward(*v.T)
            if np.isfinite(xy).any():parts.append(xy)
    return parts


def globe(fig,rect,data,coasts,*,ramip=False,significance=None,ea_box=True):
    lat,lon,t,q,land=data
    ax=axes(fig,*rect)
    ax.set(xlim=(-1.01,1.01),ylim=(-np.sin(LAT0)-.014,1.012),aspect='equal')
    ax.set_axis_off()
    edge=equator_boundary()
    clip=PathPatch(edge,facecolor='#f1f5f4',edgecolor='#607378',lw=1.8,zorder=0)
    ax.add_patch(clip)
    n=800
    w=2/n
    xs=-1+(np.arange(n)+.5)*w
    ys=xs
    X,Y=np.meshgrid(xs,ys)
    inside=X*X+Y*Y<=1.
    z=np.sqrt(np.maximum(0.,1-X*X-Y*Y))
    phi=np.degrees(np.arcsin(np.clip(Y*np.cos(LAT0)+z*np.sin(LAT0),-1,1)))
    lam=(LON0+np.degrees(np.arctan2(X,z*np.cos(LAT0)-Y*np.sin(LAT0))))%360
    nh=inside & (phi>=0)
    jj=np.clip(np.rint((phi-lat[0])/(lat[1]-lat[0])).astype(int),0,len(lat)-1)
    ii=np.rint((lam-lon[0])/(lon[1]-lon[0])).astype(int)%len(lon)
    use=nh & land[jj,ii].astype(bool) & np.isfinite(t[jj,ii]) & np.isfinite(q[jj,ii])
    rgba=np.ones((n,n,4));rgba[...,:3]=matplotlib.colors.to_rgb('#f1f5f4')
    rgba[...,:3][use]=colour(t[jj[use],ii[use]],q[jj[use],ii[use]],ramip)
    rgba[...,3]=nh
    image=ax.imshow(rgba,extent=(-1,1,-1,1),origin='lower',interpolation='nearest',zorder=1)
    image.set_clip_path(clip)
    assert not np.any(rgba[...,3][~nh])
    if significance is not None:
        sig=use & significance[jj,ii].astype(bool)
        # Project the paper's mask; hatching follows the same land cells as the colours.
        with plt.rc_context({'hatch.color':'#424d50','hatch.linewidth':.85}):
            hatch=ax.contourf(X,Y,sig.astype(float),levels=[.5,1.5],colors='none',hatches=['////'],zorder=2)
            hatch.set_clip_path(clip)
    grid=[forward(np.linspace(-180,180,721),np.full(721,v)) for v in (30,60)]
    grid+=[forward(np.full(181,v),np.linspace(0,90,181)) for v in range(-180,180,30)]
    for segs,c,lw,ls in [(grid,'#8b9a9c',.7,':'),(coasts,'#404e50',1.15,'-')]:
        lc=LineCollection(segs,colors=c,linewidths=lw,linestyles=ls,zorder=3)
        ax.add_collection(lc)
        lc.set_clip_path(clip)
    lons=np.r_[np.linspace(95,133,80),np.full(80,133),np.linspace(133,95,80),np.full(80,95),95]
    lats=np.r_[np.full(80,20),np.linspace(20,53,80),np.full(80,53),np.linspace(53,20,80),20]
    if ea_box:
        line,=ax.plot(*forward(lons,lats).T,color='#18363f',lw=2.6,zorder=4)
        line.set_clip_path(clip)
    ax.add_patch(PathPatch(edge,facecolor='none',edgecolor='#637779',lw=1.5,zorder=5))


def colour_key(fig,x,y,ramip):
    span=RAM_RANGE if ramip else OBS_RANGE
    ax=axes(fig,x,y,33,33)
    xx,yy=np.meshgrid(np.linspace(-span,span,151),np.linspace(-span,span,151))
    ax.imshow(colour(xx,yy,ramip),origin='lower',extent=(-span,span,-span,span),interpolation='nearest')
    ax.axvline(0,color=INK,lw=.9);ax.axhline(0,color=INK,lw=.9)
    ax.set(xticks=[-span,0,span],yticks=[-span,0,span])
    ax.set_xticklabels([f'−{span:g}','0',f'{span:g}'])
    ax.set_yticklabels([f'−{span:g}','0',f'{span:g}'])
    ax.tick_params(labelsize=5.9*FONT,pad=3,length=2)
    ax.tick_params(axis='y',pad=7)
    ax.set_xlabel('T',fontsize=6.2*FONT,labelpad=1)
    ax.set_ylabel('q',fontsize=6.2*FONT,labelpad=0)
    for spine in ax.spines.values():spine.set_linewidth(.8)


def timeseries(fig):
    # The upper middle of the two observation globes is reserved for this inset.
    band=axes(fig,132,254,259,80)
    band.set_axis_off()
    gx,gy=np.meshgrid(np.linspace(-1,1,400),np.linspace(-1,1,160))
    fade=np.clip((1-np.abs(gx))/.23,0,1)*np.clip((1-np.abs(gy))/.32,0,1)
    white=np.ones((*fade.shape,4));white[...,3]=.97*fade
    band.imshow(white,extent=(0,1,0,1),aspect='auto',interpolation='bilinear')
    ax=axes(fig,175,277,166,35)
    ax.set_facecolor('white')
    ax.axvspan(2011,2023,color='#f5e7c7',lw=0)
    ax.axvline(2011,color='#967a4e',lw=1.6,ls='--')
    tab=base.read_rows(ANALYSIS/'aod_land_sensitivity_20261021/annual_aod.csv')
    for ds,clr,ls in [('MERRA-2','#177bb0','-'),('MODIS','#5a4592','--')]:
        rows=[r for r in tab if r['dataset']==ds and r['mask']=='land' and 1999<=int(r['year'])<=2023]
        years=[int(r['year']) for r in rows]
        assert years==list(range(1999 if ds=='MERRA-2' else 2005,2024))
        ax.plot(years,[float(r['aod']) for r in rows],color=clr,lw=2.6,ls=ls)
    ax.set(xlim=(1998.7,2023.3),xticks=[1999,2005,2011,2017,2023],ylim=(.12,.5),yticks=[.2,.4])
    original.setup_axis(ax)
    ax.tick_params(axis='both',labelsize=6.6*FONT,pad=3)
    ay=ax.twinx()
    co=[r for r in base.read_rows(ANALYSIS/'input_validation_baseline/tables/co2_timeseries.csv')
        if r['source']=='NOAA' and 1999<=int(r['year'])<=2023]
    assert [int(r['year']) for r in co]==list(range(2000,2024))
    ay.plot([int(r['year']) for r in co],[float(r['mean']) for r in co],color=INK,lw=2.6)
    ay.set(ylim=(363,424),yticks=[370,390,410])
    ay.tick_params(axis='y',labelsize=6.6*FONT,pad=3,length=3)
    for sp in ay.spines.values():sp.set_visible(False)
    txt(fig,144,263,'EA land AOD',7.6,color=INK,weight='bold')
    txt(fig,291,263,'Global CO₂ (ppm)',7.3,color=INK,weight='bold')
    txt(fig,249,263,'MODIS',6.8,color='#5a4592')
    txt(fig,208,263,'MERRA-2',6.8,color='#177bb0')


def fig2d(fig):
    # Place the complete published panel, including its model legend and all SD bars.
    src=paper_dir/'figures/main/fig02_ramip.pdf'
    out=subprocess.check_output(['pdftoppm','-singlefile','-png','-r','260',str(src)])
    img=Image.open(io.BytesIO(out)).convert('RGB')
    w,h=img.size
    crop=img.crop((round(.549*w),round(.524*h),w,h))
    ax=axes(fig,741,280,234,167)
    ax.imshow(crop)
    ax.axis('off')


def upper(fig,obs0,obs1,ram):
    txt(fig,26,15,'AGU26   /   SAN FRANCISCO',8.2,color=TEAL,weight='bold')
    txt(fig,26,30,'Aerosol reductions reinforce summer warming and\nmoistening in East Asia under rising carbon dioxide',25.6,weight='bold')
    txt(fig,26,94,'Wooseok Jang¹    Jueun Lee²    Jin-Ho Yoon¹',10.2,weight='bold')
    txt(fig,974,94,'¹ Gwangju Institute of Science and Technology     ² Korea Advanced Institute of Science and Technology',7.8,ha='right',color=MUTED)
    rule(fig,112,color=TEAL)
    txt(fig,26,121,'Introduction',13.2,weight='bold',color=TEAL)
    txt(fig,26,143,'During 2011-2023, summers in East Asia (EA) became warmer and moister\nas regional aerosol optical depth (AOD) fell and global CO₂ rose. The\nobserved trends alone cannot separate these influences. We use coupled\nmodels to estimate the aerosol contribution, then examine how emission\ncuts change land climate and the surface energy budget.',9.1)
    txt(fig,514,121,'Study design',13.2,weight='bold',color=TEAL)
    txt(fig,514,143,'RAMIP',9.2,weight='bold')
    txt(fig,582,143,'Nine coupled models contrast SSP370-eas126aer with SSP370.\nOnly East Asian aerosol and precursor emissions differ.',8.9)
    txt(fig,514,169,'GRIMs-CCM',9.2,weight='bold')
    txt(fig,582,169,'Twenty summers (2015-2034) with prescribed 2015 SST and sea ice.\nRelative to control, CO₂ rises from 400 to 419 ppm, or BC and SO₂\nemissions fall by 30% and 60%, separately and together.',8.9)
    rule(fig,211)
    txt(fig,26,219,'01',14.5,color=TEAL,weight='bold')
    txt(fig,63,217,'Recent summer warming and moistening\ncoincide with aerosol decline',14.1,weight='bold')
    txt(fig,522,217,'Aerosol reductions add to summer warming\nand moistening in coupled simulations',14.1,weight='bold')
    txt(fig,29,256,'ERA5 land trends',9.0,color=MUTED)
    txt(fig,526,256,'RAMIP land trend response   /   JJA 2035-2049',9.0,color=MUTED)
    coasts=coastline_paths()
    for rect,dat in [((26,301,218,155),obs0),((267,301,218,155),obs1)]:
        globe(fig,rect,dat,coasts)
    with np.load(ram_f) as src:
        globe(fig,(525,295,207,157),ram,coasts,ramip=True,significance=src['humidity_significant'])
    timeseries(fig)
    txt(fig,133,459,'1999-2011',10.2,weight='bold',ha='center')
    txt(fig,375,459,'2011-2023',10.2,weight='bold',ha='center')
    txt(fig,627,456,'Nine-model mean',9.2,weight='bold',ha='center')
    txt(fig,856,267,'East Asian land means',10.1,weight='bold',ha='center')
    fig2d(fig)
    colour_key(fig,50,477,False);colour_key(fig,553,477,True)
    txt(fig,106,476,'About 40% of EA land grid cells warmed and dried in 1999-2011.\nIn 2011-2023, 63% warmed and moistened.',8.4)
    txt(fig,106,501,'Colour axes give T in K and q in g kg⁻¹ per decade.',7.6,color=MUTED)
    txt(fig,609,476,'Seven of nine models show added warming and moistening.\nGrey whiskers span ±1 SD across paired members, black across models.',8.4)
    txt(fig,609,501,'Hatching marks specific humidity responses with p < 0.1.',7.6,color=MUTED)
    rule(fig,528)


def lower(fig,grims,rows):
    # Reflow the previous proof's two approved result blocks, without recoding their panels.
    original.q2(fig,grims,rows)
    original.q3(fig,grims,rows)
    for art in fig.texts:
        s=art.get_text()
        if s=='Do aerosol cuts still warm and moisten land with SST held fixed?':
            art.set_text('Fixed-SST aerosol and CO₂ experiments show positive mean land temperature and humidity responses')
            art.set_fontsize(13.6*FONT)
        elif s=='Do higher CO₂ and aerosol cuts produce the same surface energy response?':
            art.set_text('Separate BC and SO₂ reductions brighten the surface despite opposing TOA DRE responses')
            art.set_fontsize(14.0*FONT)
    # Top-down physical coordinates in the older result blocks map to the space below 01.
    factor=(979-538)/(979-411)
    def fy(y):
        return (1-538/1000) + factor*(y-(1-411/1000))
    for ax in fig.axes:
        x,y,w,h=ax.get_position().bounds
        new_h=.90*h if (not ax.axison and ax.collections) else factor*h
        ax.set_position([x,fy(y)+(factor*h-new_h)/2,w,new_h])
    for t in fig.texts:
        x,y=t.get_position(); t.set_position((x,fy(y)))
    for a in fig.artists:
        if isinstance(a,matplotlib.lines.Line2D):
            a.set_ydata([fy(y) for y in a.get_ydata()])


def main():
    from prepare_early import OUT, prepare
    if not OUT.is_file():prepare()
    obs1,ram,_points,grims,rows=original.get_fields()
    with np.load(OUT) as d:
        assert tuple(d['period'])==(1999,2011)
        obs0=(d['latitude'],d['longitude'],d['t'],d['q'],d['land'])
    fig=plt.figure(figsize=(44,44),dpi=32,facecolor='white')
    lower(fig,grims,rows)
    upper(fig,obs0,obs1,ram)
    fig.canvas.draw()
    engine=fig.canvas.get_renderer()
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            b=t.get_window_extent(engine)
            if b.width and b.height: assert (b.x0>=-1 and b.x1<=fig.bbox.width+1 and b.y0>=-1 and b.y1<=fig.bbox.height+1),(t.get_text(),b)
    for ext,dpi in [('png',64),('pdf',115)]:
        fig.savefig(HERE/f'AGU26_layout_v2.{ext}',dpi=dpi,facecolor='white')
    # A detail at the same print scale makes the revised upper section reviewable in chat.
    from matplotlib.transforms import Bbox
    fig.savefig(HERE/'AGU26_v2_observations_RAMIP.png',dpi=62,facecolor='white',
        bbox_inches=Bbox.from_extents(.7,44*(1-.529),43.3,44*(1-.212)),pad_inches=0)
    plt.close(fig)
    print('PASS: new upper section, two original bivariate mappings, original Fig. 2d and northern-only masks.',flush=True)
if __name__=='__main__':main()

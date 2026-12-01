"""Observed map pair, four GRIMs map layers, and the selected TOA/surface inset."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MPLCONFIGDIR', '/tmp/grims-discussion-overview-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import Affine2D
from matplotlib.colors import BoundaryNorm
import numpy as np
from cartopy.io import shapereader
from shapely.geometry import box

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT/'ANALYSIS/research_reanalysis_20260921'
PAPER = ROOT/'ANALYSIS/manuscript_revised_hybrid_20261027/source'
OBS = ROOT/'ANALYSIS/part1_compound/fig4panel_data.npz'
TRENDS = ROOT/'ANALYSIS/physical_units_figures_20261021/fig1/fig01_physical_trends.npz'
W, H = 200., 188.
INK, MUTED = '#202b34', '#5d6b74'
COLORS = {'BC': '#1E90FF', 'SO2': '#DC143C', 'BCSO2': '#000000'}
LABELS = {'BC': r'$\Delta$(BC)', 'SO2': r'$\Delta$(SO$_2$)',
          'BCSO2': r'$\Delta$(BC+SO$_2$)'}

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

native = load(ROOT/'ANALYSIS/kms_poster_sst_20261005/render.py', 'overview_native')
r = native.r
biv = load(ROOT/'ANALYSIS/part1_compound/fig_bivariate_trend_p1.py', 'overview_bivariate')
chem = load(MODEL/'02_chem_radiation/chem_radiation.py', 'overview_chemistry')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_rows(path):
    return list(csv.DictReader(Path(path).open()))

def summary_rows():
    result = {}
    for rel in ['02_chem_radiation/chemistry_summary.csv', '02_chem_radiation/radiation_summary.csv',
                '03_climate_response/response_summary.csv']:
        for row in read_rows(MODEL/rel):
            if row['region']=='ea_land' and row['season']=='JJA':
                result[row['metric'], row['contrast']] = row
    return result

def prepare_data():
    output = HERE/'plot_fields.npz'
    provenance = HERE/'data_validation.json'
    if output.exists() and provenance.exists():
        info = json.loads(provenance.read_text())
        assert sha(output) == info['plot_fields_sha256']
        assert all(sha(p)==digest for p, digest in info['source_sha256'].items())
        return info
    source_paths = [OBS, TRENDS,
                    MODEL/'01_data_qc/grims_cache_index.json', MODEL/'01_data_qc/cache_index.json',
                    MODEL/'02_chem_radiation/absorption_radiation_jja.npz',
                    MODEL/'02_chem_radiation/chemistry_summary.csv',
                    MODEL/'02_chem_radiation/radiation_summary.csv',
                    MODEL/'03_climate_response/response_summary.csv',
                    MODEL/'02_chem_radiation/annual_series.csv']
    protected = {str(p): sha(p) for p in source_paths}
    climate = load(MODEL/'03_climate_response/climate_response.py', 'overview_climate')
    maps, reference, masks, _ = climate.load_climate_data()
    print('Loaded the validated climate fields.', flush=True)
    lat, lon, land = (reference[k] for k in ['lat', 'lon', 'land'])
    saved = summary_rows()
    fields = dict(lat=lat, lon=lon, land=land)
    field_checks = []
    weights = np.cos(np.deg2rad(lat))[:, None]*np.ones((1, len(lon)))
    for key, short in [('tas', 't'), ('huss', 'q'), ('swnet', 'sw')]:
        delta, p = r.style.map_difference(maps['BCSO2'][key], maps['CTRLNS'][key])
        fields[short], fields['p_'+short] = delta, p
        mean = r.style.area_mean(delta, weights, masks['ea_land'])
        np.testing.assert_allclose(mean, float(saved[key, 'BCSO2-CTRLNS']['difference']), atol=1e-9, rtol=0)
        field_checks.append(dict(metric=key, ea_land_mean=mean, matches_saved_statistics=True))
    manifest = json.loads((MODEL/'02_chem_radiation/absorption_radiation_manifest.json').read_text())
    assert sha(source_paths[4]) == manifest['cache_sha256']
    with np.load(source_paths[4]) as rad:
        np.testing.assert_array_equal(rad['years'], np.arange(2015, 2035))
        fields['toa'], fields['p_toa'] = chem.map_difference(rad['BCSO2_irf_toa'], rad['CTRLNS_irf_toa'])
    index = json.loads((MODEL/'01_data_qc/cache_index.json').read_text())['entries']
    entries = {(row['experiment'], int(row['year'])): row for row in index}
    aod = {}
    for case in ['BCSO2', 'CTRLNS']:
        years = []
        for year in range(2015, 2035):
            path = Path(entries[case, year]['path'])
            with np.load(path) as cache:
                np.testing.assert_allclose(cache['lat'], lat, atol=2e-6, rtol=0)
                np.testing.assert_array_equal(cache['lon'], lon)
                use = np.isin(cache['months'], [6, 7, 8])
                assert use.sum()==3 and int(cache['year'])==year
                years.append(cache['aod550_total'][use].mean(axis=0))
        aod[case] = np.stack(years).astype(np.float32)
    fields['aod'], fields['p_aod'] = chem.map_difference(aod['BCSO2'], aod['CTRLNS'])
    for key, short in [('aod550_total', 'aod'), ('irf_toa', 'toa')]:
        mean = r.style.area_mean(fields[short], weights, masks['ea_land'])
        np.testing.assert_allclose(mean, float(saved[key, 'BCSO2-CTRLNS']['difference']), atol=2e-6, rtol=0)
        field_checks.append(dict(metric=key, ea_land_mean=mean, matches_saved_statistics=True))
    with np.load(OBS) as obs:
        fields.update(obs_aod=obs['aod_diff'], obs_aod_lat=obs['alat'], obs_aod_lon=obs['alon'])
    with np.load(TRENDS) as obs:
        assert str(obs['t_units'])=='K decade-1' and str(obs['q_units'])=='g kg-1 decade-1'
        np.testing.assert_array_equal(obs['periods'][1], [2011, 2023])
        fields.update(obs_t=obs['bt2'], obs_q=obs['bm2'], obs_lat=obs['latitude'], obs_lon=obs['longitude'])
    annual = {}
    for row in read_rows(MODEL/'02_chem_radiation/annual_series.csv'):
        if row['region']=='ea_land' and row['season']=='JJA':
            annual.setdefault((row['metric'], row['experiment']), {})[int(row['year'])] = float(row['value'])
    bar_checks = []
    for key in ['irf_toa', 'irf_sfc']:
        for case in COLORS:
            assert set(annual[key, case])==set(range(2015, 2035))
            values = [[annual[key, c][y] for y in range(2015, 2035)] for c in [case, 'CTRLNS']]
            test = r.style.welch_result(*values)
            row = saved[key, case+'-CTRLNS']
            np.testing.assert_allclose([test['mean'], test['mean']-test['ci95_half'], test['mean']+test['ci95_half'], test['p']],
                                       [float(row[k]) for k in ['difference','ci95_low','ci95_high','p']], atol=1e-9, rtol=0)
            bar_checks.append(dict(metric=key, experiment=case,
                                  **{k:float(row[k]) for k in ['difference','ci95_low','ci95_high','p']}))
    np.savez_compressed(output, **fields)
    assert protected == {p:sha(p) for p in protected}
    info = dict(status='PASS', source_sha256=protected, plot_fields_sha256=sha(output),
                model_field_checks=field_checks, bar_checks=bar_checks,
                observed_trends='unchanged physical monthly-anomaly OLS, 2011-2023',
                observed_aod='unchanged MODIS JJA 2014-2023 minus 2005-2014',
                model_period='equal-month JJA means over 2015-2034', source_data_modified=False)
    provenance.write_text(json.dumps(info, indent=2)+'\n')
    print('PASS: five model fields and six inset means/intervals match the saved results.', flush=True)
    return info

def axes_at(fig, x, y, w, h):
    return fig.add_axes([x/W, y/H, w/W, h/H])

def text(ax, x, y, value, size=9, weight='normal', color=INK, ha='left'):
    return ax.text(x, y, value, fontsize=size, fontweight=weight, color=color,
                   ha=ha, va='center', zorder=12)

def transform(pose):
    x, y, w, h, shear, drop = pose
    return Affine2D.from_values(w/108, -drop/108, shear/53, h/53,
                               x-60*w/108-10*shear/53, y+60*drop/108-10*h/53)

def corners(pose):
    return transform(pose).transform([[60,10], [168,10], [168,63], [60,63]])

COAST = []
coast_path = Path('/home/ginseng15/.local/share/cartopy/shapefiles/natural_earth/physical/ne_50m_coastline.shp')
for geom in shapereader.Reader(coast_path).geometries():
    clipped = geom.intersection(box(60,10,168,63))
    if clipped.is_empty:
        continue
    for part in getattr(clipped, 'geoms', [clipped]):
        if part.geom_type=='LineString':
            COAST.append(np.asarray(part.coords))

def map_plane(bg, pose, lat, lon, field, *, cmap=None, levels=None, p=None, ea_box=True):
    trans = transform(pose)+bg.transData
    clip = Polygon(corners(pose), closed=True, fc='white', ec='none', zorder=2)
    bg.add_patch(clip)
    j = np.flatnonzero((np.asarray(lat)>=8)&(np.asarray(lat)<=65))
    i = np.flatnonzero((np.asarray(lon)>=58)&(np.asarray(lon)<=170))
    plotted = field[np.ix_(j,i)]
    options = {}
    if levels is not None:
        options.update(cmap=cmap, norm=BoundaryNorm(levels, cmap.N, extend='both'))
    mesh = bg.pcolormesh(lon[i], lat[j], plotted, transform=trans, shading='auto',
                         rasterized=True, zorder=3, **options)
    mesh.set_clip_path(clip)
    np.testing.assert_array_equal(np.ma.filled(mesh.get_array(), np.nan), plotted)
    for coast in COAST:
        line, = bg.plot(coast[:,0], coast[:,1], color='#222222', lw=.45, transform=trans, zorder=5)
        line.set_clip_path(clip)
    if ea_box:
        line, = bg.plot([95,133,133,95,95], [20,20,53,53,20], color='#333333', lw=.55,
                        transform=trans, zorder=6)
        line.set_clip_path(clip)
    if p is not None:
        lon2, lat2 = np.meshgrid(lon, lat)
        use = (p<.05)&(lon2>=60)&(lon2<=168)&(lat2>=10)&(lat2<=63)
        if field.ndim==2:
            use &= np.isfinite(field)
        dots = bg.scatter(lon2[use], lat2[use], s=.35, color='black', alpha=.55,
                           linewidths=0, transform=trans, zorder=7, rasterized=True)
        dots.set_clip_path(clip)
    bg.add_patch(Polygon(corners(pose), closed=True, fill=False, ec='#71828b', lw=.6, zorder=8))
    return mesh

def scalar_bar(fig, mesh, rect, ticks, horizontal=False):
    axis = axes_at(fig, *rect)
    cb = fig.colorbar(mesh, cax=axis, orientation='horizontal' if horizontal else 'vertical',
                       ticks=ticks, extend='both')
    cb.ax.tick_params(labelsize=8.3, length=2, pad=1.5)
    cb.outline.set_linewidth(.45)
    return axis

def joint_colors(t, q, tmax, qmax):
    return biv.bivariate_rgb(t/tmax, q/qmax, 1.)

def joint_legend(fig, bg, x, y, tmax, qmax, title, trend=False):
    ax = axes_at(fig, x, y, 24, 24)
    tt, qq = np.meshgrid(np.linspace(-tmax,tmax,120),np.linspace(-qmax,qmax,120))
    ax.imshow(joint_colors(tt,qq,tmax,qmax), origin='lower',
               extent=[-tmax,tmax,-qmax,qmax], aspect='auto')
    ax.axhline(0,color='#333333',lw=.45)
    ax.axvline(0,color='#333333',lw=.45)
    ax.set(xticks=[-tmax,0,tmax], yticks=[-qmax,0,qmax])
    ax.tick_params(labelsize=7.8, length=2, pad=1)
    ax.set_xlabel(r'$T$ (K decade$^{-1}$)' if trend else r'$\Delta T$ (K)', fontsize=8, labelpad=1.5)
    ax.set_ylabel(r'$q$ (g kg$^{-1}$ decade$^{-1}$)' if trend else r'$\Delta q$ (g kg$^{-1}$)', fontsize=8, labelpad=1.5)
    text(bg,x+12,y+28,title,8.6,'bold',ha='center')
    for spine in ax.spines.values():
        spine.set_linewidth(.5)

def radiation_inset(fig, bg, saved):
    ax = axes_at(fig,95,81,49,20)
    ax.axhline(0,color='#8e9ca5',lw=.6,zorder=0)
    for n, case in enumerate(COLORS):
        for x, key in enumerate(['irf_toa','irf_sfc']):
            row = saved[key,case+'-CTRLNS']
            m,lo,hi = [float(row[k]) for k in ['difference','ci95_low','ci95_high']]
            position = x+(n-1)*.23
            bar = ax.bar(position,m,width=.19,color=COLORS[case],alpha=.70,zorder=2)[0]
            err = ax.errorbar(position,m,yerr=[[m-lo],[hi-m]],fmt='none',
                              ecolor=COLORS[case],elinewidth=.8,capsize=1.7,zorder=3)
            np.testing.assert_allclose(bar.get_height(),m,atol=0,rtol=0)
            np.testing.assert_allclose(err.lines[2][0].get_segments()[0][:,1],[lo,hi],atol=1e-12)
    ax.set(xlim=(-.5,1.5),ylim=(-1,1.9),xticks=[0,1],xticklabels=['TOA','Surface'],yticks=[-1,0,1])
    ax.set_ylabel(r'W m$^{-2}$',fontsize=8.5,labelpad=1)
    ax.tick_params(labelsize=8.5,length=2,pad=1.5)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#8e9ca5')
    text(bg,119.5,105,r'EA land aerosol SW $\Delta$DRE',9.3,'bold',ha='center')
    for y,case in zip([99,93,87],COLORS):
        bg.add_patch(Rectangle((151,y-1.1),2.2,2.2,fc=COLORS[case],ec='none',alpha=.70,zorder=10))
        text(bg,155,y,LABELS[case],9)
    text(bg,151,81,'95% confidence intervals',7.6,color=MUTED)

def main():
    data_report = prepare_data()
    with np.load(HERE/'plot_fields.npz') as archive:
        d = {k:archive[k] for k in archive.files}
    poses = dict(obs_aod=(3,109,58,23,8,2),obs_tq=(3,64,58,23,8,2),
                 aod=(92,145,76,23,11,3),toa=(92,110,76,23,11,3),
                 sw=(92,46,76,23,11,3),tq=(92,11,76,23,11,3))
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'mathtext.default':'regular',
                         'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig = plt.figure(figsize=(W/25.4,H/25.4))
        bg = axes_at(fig,0,0,W,H)
        bg.set(xlim=(0,W),ylim=(0,H))
        bg.axis('off')
        for corner in range(4):
            pts = np.array([corners(poses[k])[corner] for k in ['aod','toa','sw','tq']])
            bg.plot(pts[:,0],pts[:,1],color='#b3c2cc',lw=.6,ls=(0,(4,4)),zorder=0)
        for left,right in [('obs_aod','aod'),('obs_tq','tq')]:
            for lc,rc in [(1,0),(2,3)]:
                pts = np.array([corners(poses[left])[lc],corners(poses[right])[rc]])
                bg.plot(pts[:,0],pts[:,1],color='#9fb2be',lw=.7,ls=(0,(4,4)),zorder=0)
        text(bg,3,150,'Observed changes',11,'bold')
        text(bg,92,181,'GRIMs-CCM',11,'bold')
        text(bg,92,176,r'$\Delta$(BC+SO$_2$), JJA 2015-2034',8.8)
        text(bg,3,140,'MODIS AOD change',9.6,'bold')
        text(bg,3,135,'2014-2023 minus 2005-2014',8.2,color=MUTED)
        obs_levels = np.linspace(-.3,.3,21)
        mesh = map_plane(bg,poses['obs_aod'],d['obs_aod_lat'],d['obs_aod_lon'],d['obs_aod'],
                          cmap=r.BUBR,levels=obs_levels)
        scalar_bar(fig,mesh,(9,101,44,1.8),[-.3,0,.3],horizontal=True)
        text(bg,3,94,'Temperature and humidity',9.6,'bold')
        text(bg,3,89,'ERA5 trends, 2011-2023',8.2,color=MUTED)
        map_plane(bg,poses['obs_tq'],d['obs_lat'],d['obs_lon'],joint_colors(d['obs_t'],d['obs_q'],1.5,1.5))
        for key,title,source_key in [('aod',r'AOD$_{550}$ response','aod550_total'),
                                      ('toa',r'TOA aerosol SW $\Delta$DRE (W m$^{-2}$)','irf_toa'),
                                      ('sw',r'Net surface SW response (W m$^{-2}$)','swnet')]:
            label,unit,cmap_name,levels,ticks,land_only = r.ROWS[source_key]
            cmap = r.BUBR if cmap_name=='BuBr' else plt.get_cmap(cmap_name)
            pose = poses[key]
            text(bg,pose[0],pose[1]+26,title,9.5,'bold')
            mesh = map_plane(bg,pose,d['lat'],d['lon'],d[key],cmap=cmap,levels=levels,p=d['p_'+key])
            scalar_bar(fig,mesh,(184,pose[1]+2,1.6,18),[ticks[0],0,ticks[-1]])
        text(bg,92,37,'Land temperature and humidity response',9.5,'bold')
        rgb = joint_colors(np.where(d['land'],d['t'],np.nan),np.where(d['land'],d['q'],np.nan),.5,.4)
        both = np.where(d['land'] & (d['p_t']<.05) & (d['p_q']<.05),0.,1.)
        map_plane(bg,poses['tq'],d['lat'],d['lon'],rgb,p=both)
        joint_legend(fig,bg,13,14,1.5,1.5,'ERA5 trends',trend=True)
        joint_legend(fig,bg,58,14,.5,.4,'GRIMs response')
        radiation_inset(fig,bg,summary_rows())
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for axis in fig.axes:
            artists = list(axis.texts)
            if axis.axison:
                artists += [axis.title,axis.xaxis.label,axis.yaxis.label,
                            *axis.get_xticklabels(),*axis.get_yticklabels()]
            for artist in artists:
                if not artist.get_visible() or not artist.get_text():
                    continue
                bounds = artist.get_window_extent(renderer)
                assert bounds.x0>=-1 and bounds.x1<=fig.bbox.width+1, f'Horizontal clipping: {artist.get_text()}'
                assert bounds.y0>=-1 and bounds.y1<=fig.bbox.height+1, f'Vertical clipping: {artist.get_text()}'
        for ext,dpi in [('png',300),('pdf',600),('svg',600)]:
            fig.savefig(HERE/f'fig05_discussion_overview.{ext}',dpi=dpi,facecolor='white')
        plt.close(fig)
    manuscript = subprocess.check_output(['git','show','origin/main:manuscript.tex'],cwd=PAPER,text=True)
    for notation in [r'$\Delta$(BC)',r'$\Delta$(SO$_2$)',r'$\Delta$(BC + SO$_2$)']:
        assert notation in manuscript
    validation = dict(status='PASS',selected_inset='B, TOA and surface aerosol SW DRE',
                      legend_labels=LABELS,model_maps='Delta(BC+SO2)',ramip_included=False,
                      figure_size_mm=[W,H],model_grid='native, affine display transform only',
                      observational_fields='unchanged Fig. 1 physical fields',
                      map_cell_mismatches=0,bar_value_mismatches=0,
                      source_report='data_validation.json',
                      manuscript_revision=subprocess.check_output(['git','rev-parse','origin/main'],cwd=PAPER,text=True).strip(),
                      source_data_modified=False,
                      output_sha256={ext:sha(HERE/f'fig05_discussion_overview.{ext}') for ext in ['png','pdf','svg']})
    (HERE/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print('PASS: six maps, selected B inset, and manuscript response labels rendered.',flush=True)

if __name__=='__main__':
    main()

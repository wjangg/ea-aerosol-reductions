#!/usr/bin/env python
"""Restyle completed ERA5 diagnostics. No raw reads, fits, or source-file writes.

Layout adapted from research_reanalysis_20260921/05_slide_revision_20260922/
render_revision.py; visual reference is Overleaf commit 21962def, Fig. 4 and S3.
Only cached fields/statistics are rendered. Existing analyses remain untouched.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROCESS = BASE / 'era5_moistening_process_20260928'
VERTICAL = BASE / 'era5_vertical_advection_20260929'
SECTIONS = BASE / 'era5_vertical_sections_20260928'
OCEAN = BASE / 'era5_ocean_constraint_20260928'
OLD = BASE / 'era5_humidity_followup_20260910'
REPO = BASE.parent / 'latex_ppt'
COMMIT = '21962defb409a47c8a69b674023e63e8e0fc810e'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/era5-presentation-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
from netCDF4 import Dataset
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.titlesize': 12, 'axes.labelsize': 10,
                     'xtick.labelsize': 9, 'ytick.labelsize': 9,
                     'hatch.linewidth': .35, 'pdf.fonttype': 42,
                     'savefig.facecolor': 'white'})
PR = ccrs.PlateCarree()
COAST = Path('/home/ginseng15/.local/share/cartopy/shapefiles/natural_earth/physical/ne_50m_coastline.shp')
GEOMETRIES = list(Reader(COAST).geometries())
LEVEL_COLORS = ['black', '#1E90FF']
OCEAN_COLORS = ['#E69F00', '#1E90FF', '#2CA02C']
OCEAN_NAMES = ['EA_ocean', 'SCS_ocean', 'WNP_ocean']
OCEAN_LABELS = ['EA ocean', 'South China Sea', 'Western North Pacific']
Q = r'g kg$^{-1}$'
QTREND = Q + r' yr$^{-1}$'
ADV = Q + r' d$^{-1}$'
ADVTREND = ADV + r' yr$^{-1}$'
INPUTS = [PROCESS/'masks.nc', PROCESS/'annual_diagnostics.nc', PROCESS/'change_maps.nc',
          PROCESS/'regional_statistics.csv', PROCESS/'checks.json', OLD/'change_maps.nc',
          SECTIONS/'sections.nc', VERTICAL/'change_maps.nc', VERTICAL/'regional_statistics.csv',
          VERTICAL/'checks.json', OCEAN/'diagnostics.nc', OCEAN/'statistics.csv', OCEAN/'performance.csv']
OUTPUTS = []


def read_nc(path, names=None):
    with Dataset(path) as d:
        return {k: np.asarray(np.ma.filled(d[k][:], np.nan), float)
                for k in (names if names is not None else d.variables)}


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def select(rows, **filters):
    found = [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]
    if len(found) != 1:
        raise ValueError(f'Expected one statistic, found {len(found)}: {filters}')
    return found[0]


def panel(ax, letter, title=None):
    ax.text(0, 1.035, letter, transform=ax.transAxes, ha='left', va='bottom',
            fontsize=12.5, fontweight='bold')
    if title:
        ax.set_title(title, fontweight='bold', pad=9)


def map_base(ax, extent=(90, 150, 10, 60), bottom=True, left=True):
    ax.set_extent(extent, PR)
    ax.set_facecolor('#eeeeee')
    ax.add_geometries(GEOMETRIES, PR, facecolor='none', edgecolor='black', linewidth=.55, zorder=4)
    ax.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20], color='black', lw=.9, transform=PR, zorder=5)
    ax.set_xticks([x for x in (90, 110, 130, 150) if extent[0] <= x <= extent[1]], crs=PR)
    ax.set_yticks([y for y in (20, 40, 60) if extent[2] <= y <= extent[3]], crs=PR)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(length=2.5, labelbottom=bottom, labelleft=left)


def draw_map(ax, lon, lat, field, p, levels, bottom=True, left=True, extent=(90, 150, 10, 60)):
    map_base(ax, extent, bottom, left)
    cmap = plt.get_cmap('BrBG')
    mesh = ax.pcolormesh(lon, lat, np.ma.masked_invalid(field), cmap=cmap,
                        norm=BoundaryNorm(levels, cmap.N, extend='both'),
                        transform=PR, shading='auto', rasterized=True)
    if p is not None:
        xx, yy = np.meshgrid(lon[::4], lat[::4])
        sig = (p[::4, ::4] < .05) & np.isfinite(field[::4, ::4])
        ax.scatter(xx[sig], yy[sig], s=.8, color='black', alpha=.45,
                   linewidths=0, transform=PR, zorder=3)
    return mesh


def forest_base(ax, unit):
    ax.axvline(0, color='#687487', lw=.8, zorder=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#748091')
    ax.tick_params(axis='y', length=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
    ax.set_xlabel(unit)


def draw_forest(ax, rows, labels, colors, unit, annotate=False):
    forest_base(ax, unit)
    artists = []
    for i, (r, color) in enumerate(zip(rows, colors)):
        value, low, high, p = [float(r[k]) for k in ('estimate', 'low', 'high', 'p')]
        y = len(rows) - 1 - i
        artist = ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt='o',
                            color=color, mfc=color if np.isfinite(p) and p < .05 else 'white',
                            mec=color, mew=1.5, ms=7, lw=1.7, capsize=3.5)
        artists.append(artist)
        if annotate:
            ax.text(value, y+.18, f'{value:+.4f}', ha='center', fontsize=9)
    low = min(0., *(float(r['low']) for r in rows))
    high = max(0., *(float(r['high']) for r in rows))
    pad = max(high-low, 1.e-6)*.18
    ax.set_xlim(low-pad, high+pad)
    ax.set_ylim(-.55, len(rows)-.45)
    ax.set_yticks(np.arange(len(rows))[::-1], labels)
    return artists


def colorbar(fig, mesh, position, limit, unit, label):
    ax = fig.add_axes(position, label=label)
    cb = fig.colorbar(mesh, cax=ax, ticks=np.linspace(-limit, limit, 5), extend='both')
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
    # Long tendency units need two lines; the same units repeat under the forest.
    short = unit.replace(r' d$^{-1}$', '\n' + r'd$^{-1}$') if 'd$' in unit else unit
    cb.ax.set_title('[' + short + ']', fontsize=8, pad=9)
    cb.ax.tick_params(length=2.5)
    return cb


def map_figure(lon, lat, items, columns=('925 hPa', '850 hPa'), offset=0):
    n = len(items)
    single = len(columns) == 1
    fig = plt.figure(figsize=(11.5, 2.9*n+.35))
    gs = fig.add_gridspec(n, len(columns), left=.075, right=.54 if single else .65, top=1-.48/fig.get_figheight(),
                          bottom=.45/fig.get_figheight(), hspace=.36, wspace=.075)
    for i, item in enumerate(items):
        axes = []
        for j, title in enumerate(columns):
            ax = fig.add_subplot(gs[i, j], projection=PR, label=f'map-{i}-{j}')
            mesh = draw_map(ax, lon, lat, item['fields'][j], item['ps'][j],
                            np.linspace(-item['limit'], item['limit'], 17),
                            bottom=i == n-1, left=j == 0)
            if single:
                ax.set_anchor('E')
            panel(ax, chr(97+offset+i*(len(columns)+1)+j), title if i == 0 else None)
            if i == 0:
                ax.title.set_color(LEVEL_COLORS[j] if len(columns) == 2 else 'black')
            if j == 0:
                ax.text(-.22, .5, item['label'], transform=ax.transAxes, rotation=90,
                        va='center', ha='center', fontweight='bold', fontsize=13)
            if 'winds' in item:
                u, v = item['winds'][j]
                wind = ax.quiver(lon[::12], lat[::12], u[::12, ::12], v[::12, ::12],
                                 transform=PR, scale=160, width=.0021, color='#333333')
                ax.quiverkey(wind, .72, .91, 5, r'5 m s$^{-1}$', coordinates='axes',
                             labelpos='E', fontproperties={'size': 8})
            axes.append(ax)
        fig.canvas.draw()
        pos = axes[-1].get_position()
        colorbar(fig, mesh, [.58 if single else .67, pos.y0, .011, pos.height], item['limit'], item['unit'], f'colorbar-{i}')
        forest = fig.add_axes([.805, pos.y0, .175, pos.height], label=f'forest-{i}')
        draw_forest(forest, item['stats'], item.get('stat_labels', columns),
                    LEVEL_COLORS[:len(item['stats'])], item['unit'])
        panel(forest, chr(97+offset+i*(len(columns)+1)+len(columns)), 'EA land mean' if i == 0 else None)
    return fig


def save(fig, stem):
    destination = HERE / stem
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(destination.with_suffix(suffix), dpi=200 if suffix == '.png' else 240,
                    bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
    OUTPUTS.append(stem)
    print(f'Rendered {stem}', flush=True)


def save_maps(lon, lat, items, stem, columns=('925 hPa', '850 hPa')):
    save(map_figure(lon, lat, items, columns), stem)
    if len(items) == 4:
        for half in range(2):
            save(map_figure(lon, lat, items[half*2:half*2+2], columns, offset=half*6),
                 stem+f'_slide{half+1}')


def render_process():
    assert json.loads((PROCESS/'checks.json').read_text())['verify']['status'] == 'PASS'
    m = read_nc(PROCESS/'masks.nc')
    changes = read_nc(PROCESS/'change_maps.nc')
    old = read_nc(OLD/'change_maps.nc', [x for t in ('q925', 'q850', 'q2m') for x in (t, t+'_p')])
    winds = read_nc(PROCESS/'annual_diagnostics.nc', ['u_P1', 'v_P1'])
    rows = read_csv(PROCESS/'regional_statistics.csv')
    def stat(variable, lev, mask=None):
        return select(rows, variable=variable, level=lev, mask_id=mask or f'level{lev}_land',
                      comparison='OLS_trend', window='2011-2023', reference='P1', resolution='native')
    q = np.stack([np.where(m['stencil_valid'][j], old[f'q{lev}'][1], np.nan) for j, lev in enumerate((925, 850))])
    qitem = dict(label='$q$', unit=QTREND, fields=q,
                 ps=np.stack([old[f'q{lev}_p'][1] for lev in (925, 850)]), limit=.12,
                 stats=[stat('q', lev) for lev in (925, 850)],
                 winds=[tuple(np.where(m['stencil_valid'][j], winds[k][j], np.nan) for k in ('u_P1', 'v_P1')) for j in range(2)])
    def advitem(key, label):
        return dict(label=label, unit=ADVTREND, fields=changes[key][1], ps=changes[key+'_p'][1],
                    limit=.12, stats=[stat(key, lev) for lev in (925, 850)])
    save_maps(m['lon'], m['lat'], [qitem, advitem('Ah', '$A_h$')], 'process/fig01_lower_state_advection')
    items = [advitem(k, label) for k, label in zip(('Ah', 'Aq', 'Av', 'Across'),
                                                  ('$A_h$', '$A_q$', '$A_v$', '$A_{cross}$'))]
    save_maps(m['lon'], m['lat'], items, 'process/fig02_advection_partition')
    items = []
    for key, label, unit, limit in [('q2m', r'q$_{2m}$', QTREND, .12), ('E', '$E$', r'mm d$^{-1}$ yr$^{-1}$', .08)]:
        source = old if key == 'q2m' else changes
        items.append(dict(label=label, unit=unit, limit=limit,
                          fields=[np.where(m['whole_land'], source[key][1], np.nan)],
                          ps=[source[key+'_p'][1]], stats=[stat(key, 'surface', mask) for mask in ('whole_land', 'common_land')],
                          stat_labels=['Whole', 'Common']))
    save_maps(m['lon'], m['lat'], items, 'process/fig03_surface_supply', columns=('2011–2023 trend',))


def render_vertical():
    assert json.loads((VERTICAL/'checks.json').read_text())['status'] == 'PASS'
    d = read_nc(VERTICAL/'change_maps.nc')
    rows = read_csv(VERTICAL/'regional_statistics.csv')
    terms = ('q', 'Ah', 'Avert', 'Aresolved')
    labels = ('$q$', '$A_h$', '$A_{vert}$', '$A_h+A_{vert}$')
    def stat(key, lev, sample, comparison, window):
        return select(rows, variable=key, level=lev, sample=sample, comparison=comparison, window=window)
    for kind, comp, window, stem in [('trend', 'trend', '2011-2023', 'fig01_late_trend'),
                                     ('change', 'mean_difference', 'P2-P1', 'fig02_period_difference')]:
        items = []
        for key, label in zip(terms, labels):
            unit = Q if key == 'q' else ADV
            if kind == 'trend': unit += r' yr$^{-1}$'
            items.append(dict(label=label, unit=unit, fields=d[key+'_'+kind], ps=d[key+'_'+kind+'_p'],
                              limit=.12 if kind == 'trend' else (.8 if key == 'q' else .6),
                              stats=[stat(key, lev, f'level{lev}_land', comp, window) for lev in (925, 850)]))
        save_maps(d['lon'], d['lat'], items, 'vertical/'+stem)
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.4))
    fig.subplots_adjust(left=.10, right=.98, bottom=.10, top=.90, hspace=.65, wspace=.48)
    for j, lev in enumerate((925, 850)):
        ax = axes[j, 0]
        rr = [stat(k, lev, 'common_land', 'trend', '2011-2023') for k in terms[1:]]
        forest_base(ax, ADV)
        for i, row in enumerate(rr):
            for period, offset, color, marker in [('P1', .12, '#777777', 's'), ('P2', -.12, 'black', 'o')]:
                ax.plot(float(row[period+'_mean']), 2-i+offset, marker, color=color, ms=6,
                        label=period if i == 0 else None)
        ax.set_yticks([2, 1, 0], labels[1:]); ax.set_ylim(-.5, 2.6)
        ax.legend(loc='upper right', frameon=False, fontsize=9, ncol=2)
        ax.text(-.31, .5, f'{lev} hPa', rotation=90, transform=ax.transAxes, fontsize=13,
                fontweight='bold', va='center', ha='center')
        panel(ax, chr(97+j*3), 'Period means' if j == 0 else None)
        for col, comp, window, title, unit in [(1, 'mean_difference', 'P2-P1', 'P2 − P1', ADV),
                                               (2, 'trend', '2011-2023', '2011–2023 trend', ADVTREND)]:
            rr = [stat(k, lev, 'common_land', comp, window) for k in terms[1:]]
            draw_forest(axes[j, col], rr, labels[1:], ['black']*3, unit, annotate=True)
            panel(axes[j, col], chr(97+j*3+col), title if j == 0 else None)
    # Matching scales down each column; values/intervals are read from the same CSV.
    for col in range(3):
        lo = min(ax.get_xlim()[0] for ax in axes[:, col]); hi = max(ax.get_xlim()[1] for ax in axes[:, col])
        for ax in axes[:, col]: ax.set_xlim(lo, hi)
    save(fig, 'vertical/fig03_regional_balance')


def render_sections():
    m = read_nc(PROCESS/'masks.nc', ['lat', 'lon', 'lsm'])
    fig = plt.figure(figsize=(8.5, 4.9))
    ax = fig.add_axes([.08, .12, .56, .78], projection=PR)
    map_base(ax, extent=(95, 150, 10, 55))
    ax.set_facecolor('#f2f6f7')
    ax.pcolormesh(m['lon'], m['lat'], np.ma.masked_where(m['lsm'] <= .5, m['lsm']),
                  cmap=matplotlib.colors.ListedColormap(['#e3ded4']), vmin=0, vmax=1, transform=PR, rasterized=True)
    handles = []
    for xy, w, h, color, label in [((100,25),45,10,'black','EW: 25–35°N mean'),
                                  ((110,15),15,35,'#1E90FF','NS: 110–125°E mean')]:
        ax.add_patch(Rectangle(xy,w,h,fill=False,edgecolor=color,lw=1.7,transform=PR,zorder=6))
        handles.append(Patch(facecolor='none',edgecolor=color,label=label))
    ax.legend(handles=handles,loc='center left',bbox_to_anchor=(1.05,.55),frameon=False,fontsize=10)
    panel(ax, 'a', 'Section averaging bands')
    save(fig, 'sections/fig00_section_locations')
    with Dataset(SECTIONS/'sections.nc') as ds:
        assert ds.complete == 1
        groups = {name: {k:np.asarray(np.ma.filled(v[:],np.nan),float) for k,v in g.variables.items()}
                  for name,g in ds.groups.items()}
    for kind, limit, unit, stem in [('change',.6,Q,'fig01_period_difference'), ('trend',.08,QTREND,'fig02_late_trend')]:
        fig = plt.figure(figsize=(11.6, 4.7))
        gs = fig.add_gridspec(2,2,height_ratios=[9,1],left=.07,right=.87,top=.89,bottom=.15,hspace=.10,wspace=.13)
        for col, name in enumerate(('EW','NS')):
            g=groups[name]; x,p=g['x'],g['level']
            ax=fig.add_subplot(gs[0,col]); ax.set_facecolor('#dedede')
            mesh=ax.pcolormesh(x,p,np.ma.masked_invalid(g[kind]),cmap='BrBG',
                               norm=BoundaryNorm(np.linspace(-limit,limit,17),256,extend='both'),shading='auto',rasterized=True)
            cont=ax.contour(x,p,g['P1'],levels=np.arange(2,21,2),colors='#555555',linewidths=.6)
            ax.clabel(cont,fmt='%g',fontsize=8,inline=True)
            low=np.where((g['coverage']>0)&(g['coverage']<.5),1.,np.nan)
            if np.isfinite(low).any(): ax.contourf(x,p,low,levels=[.5,1.5],colors='none',hatches=['////'])
            ii,jj=np.indices(g[kind].shape)
            sig=(g[kind+'_p']<.05)&(g['coverage']>=.5)&(jj%4==0)&np.isfinite(g[kind])
            ax.scatter(x[jj[sig]],p[ii[sig]],s=2,c='black',alpha=.45,linewidths=0,zorder=4)
            ax.set_ylim(1000,500);ax.set_xlim(x[0],x[-1]);ax.set_yticks([1000,925,850,700,600,500])
            ax.tick_params(labelbottom=False,labelleft=col==0)
            if col==0: ax.set_ylabel('Pressure [hPa]')
            for lev in (925,850): ax.axhline(lev,color='.3',ls=':',lw=.5)
            panel(ax,chr(97+col),'EW: 25–35°N mean' if col==0 else 'NS: 110–125°E mean')
            strip=fig.add_subplot(gs[1,col],sharex=ax)
            frac=g['surface_land_fraction']*100
            strip.fill_between(x,0,frac,color='#ac956b',linewidth=0)
            strip.fill_between(x,frac,100,color='#96c4db',linewidth=0)
            strip.set_ylim(0,100);strip.set_yticks([0,100]);strip.tick_params(axis='y',labelsize=7,labelleft=col==0)
            if col==0: strip.set_ylabel('Land\n[%]',fontsize=8)
            ticks=np.arange(100,146,10) if col==0 else np.arange(15,51,10)
            strip.set_xticks(ticks);strip.set_xlabel('Longitude [°E]' if col==0 else 'Latitude [°N]')
        pos=ax.get_position()
        colorbar(fig,mesh,[.90,pos.y0,.012,pos.height],limit,unit,'section-colorbar')
        save(fig,'sections/'+stem)


def render_ocean_reference():
    d=read_nc(OCEAN/'diagnostics.nc'); rows=read_csv(OCEAN/'statistics.csv')
    lat,lon=d['lat'],d['lon']
    fig=plt.figure(figsize=(9.5,5.3));ax=fig.add_axes([.07,.14,.57,.76],projection=PR)
    map_base(ax,extent=(95,150,10,55));ax.set_facecolor('#f2f6f7')
    ax.pcolormesh(lon,lat,np.ma.masked_where(d['lsm']<=.5,d['lsm']),cmap=matplotlib.colors.ListedColormap(['#e3ded4']),transform=PR,rasterized=True)
    ax.pcolormesh(lon,lat,np.ma.masked_where(d['land_mask']<=0,d['land_mask']),cmap=matplotlib.colors.ListedColormap(['#aaa9a4']),transform=PR,rasterized=True)
    for i,(s,n,w,e) in enumerate([(20,53,95,133),(10,22,105,120),(15,35,125,150)]):
        ax.pcolormesh(lon,lat,np.ma.masked_where(d['ocean_mask'][i]<=0,d['ocean_mask'][i]),
                      cmap=matplotlib.colors.ListedColormap([OCEAN_COLORS[i]]),alpha=.22,transform=PR,rasterized=True)
        ax.add_patch(Rectangle((w,s),e-w,n-s,fill=False,edgecolor=OCEAN_COLORS[i],lw=1.5,transform=PR,zorder=6))
    wind=ax.quiver(lon[::12],lat[::12],d['u850_P1'][::12,::12],d['v850_P1'][::12,::12],
                   transform=PR,color='#333333',scale=130,width=.0024,zorder=5)
    ax.quiverkey(wind,1.15,.16,5,r'5 m s$^{-1}$',coordinates='axes',labelpos='E')
    ax.legend(handles=[Patch(facecolor='#aaa9a4',label='EA target land')]+
               [Patch(facecolor=c,alpha=.6,label=t) for c,t in zip(OCEAN_COLORS,OCEAN_LABELS)],
               loc='center left',bbox_to_anchor=(1.06,.55),frameon=False)
    panel(ax,'a','Fixed comparison regions');save(fig,'ocean_reference/fig00_regions_circulation')
    fig,axes=plt.subplots(2,3,figsize=(12.1,5.9),sharex=True,sharey='row')
    fig.subplots_adjust(left=.075,right=.985,top=.86,bottom=.11,wspace=.14,hspace=.45)
    for i,label in enumerate(OCEAN_LABELS):
        top,bottom=axes[:,i]
        for ax in (top,bottom):
            ax.axvspan(1998.5,2011,color='.95',zorder=0);ax.axvline(2011,color='.5',ls=':',lw=.8)
            ax.axhline(0,color='#748091',lw=.7);ax.set_xlim(1998.5,2023.5);ax.set_xticks([1999,2011,2023])
            ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        top.plot(d['year'],d['observed'],'o-',color='black',lw=1.6,ms=3,label='Actual')
        top.plot(d['year'],d['predicted'][i],'s-',color=OCEAN_COLORS[i],lw=1.6,ms=3,label='Fixed-ratio prediction')
        top.legend(loc='upper left',fontsize=8,frameon=False)
        bottom.plot(d['year'],d['residual'][i],'o-',color=OCEAN_COLORS[i],lw=1.6,ms=3)
        panel(top,chr(97+i),label);panel(bottom,chr(100+i),'Actual − predicted');bottom.set_xlabel('Year')
    axes[0,0].set_ylabel('q anomaly ['+Q+']');axes[1,0].set_ylabel('Residual ['+Q+']')
    save(fig,'ocean_reference/fig01_timeseries')
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.0),sharey=True)
    fig.subplots_adjust(left=.18,right=.98,bottom=.14,top=.79,wspace=.20)
    target_styles=[('observed','Actual','black'),('predicted','Prediction','#1E90FF'),('residual','Residual','#E69F00')]
    for col,(key,low,high,pkey,unit,title) in enumerate([
        ('slope','ols_low','ols_high','ols_p',QTREND,'2011–2023 trend'),
        ('change','change_low','change_high','change_p',Q,'P2 − P1')]):
        ax=axes[col];forest_base(ax,unit)
        for i,name in enumerate(OCEAN_NAMES):
            for k,(target,label,color) in enumerate(target_styles):
                r=select(rows,case='primary',ocean=name,target=target);v=float(r[key]);p=float(r[pkey])
                ax.errorbar(v,2-i+(1-k)*.22,xerr=[[v-float(r[low])],[float(r[high])-v]],fmt='o',
                            color=color,mfc=color if p<.05 else 'white',mew=1.4,ms=6,capsize=3,
                            label=label if i==0 else None)
        ax.set_yticks([2,1,0],OCEAN_LABELS);ax.set_ylim(-.55,2.55);panel(ax,chr(97+col),title)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.58,1),ncol=3,frameon=False)
    save(fig,'ocean_reference/fig02_change_comparison')
    fig=plt.figure(figsize=(11.3,6.8))
    gs=fig.add_gridspec(2,3,left=.07,right=.87,bottom=.08,top=.92,wspace=.09,hspace=.25)
    for row,(kind,limit,unit,label) in enumerate([('slope',.12,QTREND,'Trend'),('change',.8,Q,'P2 − P1')]):
        for col,(key,title) in enumerate([('observed','Actual'),('predicted','Prediction'),('residual','Residual')]):
            ax=fig.add_subplot(gs[row,col],projection=PR)
            mesh=draw_map(ax,lon,lat,d[key+'_'+kind][0],None,np.linspace(-limit,limit,17),
                          bottom=row==1,left=col==0,extent=(95,135,20,55))
            panel(ax,chr(97+row*3+col),title if row==0 else None)
            if col==0: ax.text(-.25,.5,label,transform=ax.transAxes,rotation=90,va='center',fontsize=13,fontweight='bold')
        fig.canvas.draw();pos=ax.get_position()
        colorbar(fig,mesh,[.89,pos.y0,.011,pos.height],limit,unit,f'ocean-colorbar-{row}')
    save(fig,'ocean_reference/fig03_spatial_comparison')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def git_fingerprint():
    return {key:hashlib.sha256(subprocess.check_output(['git','-C',str(REPO),*args])).hexdigest()
            for key,args in [('status',['status','--porcelain=v1']),('diff',['diff','--binary']),
                             ('staged',['diff','--cached','--binary'])]}


def main():
    before={str(p.relative_to(BASE)):sha(p) for p in INPUTS}; git_before=git_fingerprint()
    render_process();render_sections();render_vertical();render_ocean_reference()
    after={str(p.relative_to(BASE)):sha(p) for p in INPUTS}
    assert before==after, 'A source analysis changed during rendering'
    assert git_before==git_fingerprint(), 'Overleaf worktree changed during rendering'
    manifest=dict(status='PASS',reference_commit=COMMIT,inputs_sha256=before,overleaf_fingerprint=git_before,
                  script_sha256=sha(Path(__file__)),outputs=OUTPUTS,
                  output_sha256={stem+ext:sha(HERE/(stem+ext)) for stem in OUTPUTS for ext in ('.png','.pdf')},
                  notes='Rendering only. Fixed, shared discrete scales; native cells; OLS p for trend markers; no statistical refits.')
    (HERE/'render_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'PASS: {len(OUTPUTS)} figures; source files and Overleaf fingerprints unchanged.',flush=True)


if __name__=='__main__':
    main()

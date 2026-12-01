"""Compact exploratory figures from verified saved monthly-state diagnostics."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
from monthly_tw import HERE, ANALYSIS, sha256, stull, stull_valid, rh_from_tq, rh_from_dewpoint, ols_beta

sys.path.insert(0, str(ANALYSIS/'research_reanalysis_20260921/05_slide_revision_20260922'))
import render_revision as legacy

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 180})
COLORS = {'CO2': '#E69F00', 'BCSO2': '#000000', 'BC': '#1E90FF', 'SO2': '#DC143C'}
LABELS = {'BCSO2': r'BC+SO$_2$', 'CO2': r'CO$_2$', 'BC': 'BC', 'SO2': r'SO$_2$'}
METRICS = {'t': (r'$T_{2m}$', '°C'), 'q': (r'$q_{2m}$', 'g kg$^{-1}$'), 'tw': (r'$T_w$', '°C')}
ASSETS = []
FIGURES = []
CHECKS = {}
# Park et al. Fig. 2 warm palette, oriented for positive Tw rather than ExTx-ExTw.
# Negative values remain brown; zero is white; positive values run yellow to red.
TW_CMAP = LinearSegmentedColormap.from_list('Park_tw', [
    (0, '#543005'), (.1, '#8c510a'), (.2, '#bf812d'), (.3, '#dfc27d'),
    (.4, '#f6e8c3'), (.5, '#ffffff'), (.58, '#ffff99'), (.68, '#ffff00'),
    (.76, '#ffb300'), (.84, '#ff6600'), (.92, '#ff2600'), (1, '#d90000')])
if 'Park_tw' not in matplotlib.colormaps:
    matplotlib.colormaps.register(TW_CMAP)


def table(name):
    with (HERE/name).open() as handle:
        return list(csv.DictReader(handle))


def save(fig, name):
    assert not [text.get_text() for text in fig.texts if text.get_text()], 'No overall title or embedded caption'
    for suffix in ('png', 'pdf'):
        path = HERE/f'{name}.{suffix}'
        fig.savefig(path, bbox_inches='tight')
        ASSETS.append(dict(path=path.name, sha256=sha256(path)))
    FIGURES.append(fig)


def map_ax(fig, slot, lat, lon, values, title, limit, show_y=True, pvalues=None):
    ax = fig.add_subplot(slot, projection=ccrs.PlateCarree())
    image = ax.pcolormesh(lon, lat, values, cmap=TW_CMAP,
                          norm=BoundaryNorm(np.linspace(-limit, limit, 25), TW_CMAP.N, extend='both'),
                          transform=ccrs.PlateCarree(), shading='auto', rasterized=True)
    np.testing.assert_array_equal(np.ma.filled(image.get_array(), np.nan).ravel(), np.asarray(values).ravel())
    era_style.map_base(ax, extent=(90, 150, 10, 60), left=show_y)
    if pvalues is not None:
        xx, yy = np.meshgrid(lon[::4], lat[::4])
        sig = (pvalues[::4, ::4] < .05) & np.isfinite(values[::4, ::4])
        dots = ax.scatter(xx[sig], yy[sig], s=.8, color='black', alpha=.45,
                          linewidths=0, transform=ccrs.PlateCarree(), rasterized=True)
        np.testing.assert_array_equal(dots.get_offsets(), np.column_stack((xx[sig], yy[sig])))
    ax.set_title(title, loc='left', weight='bold', fontsize=11)
    ax.tick_params(labelsize=9, length=2.5)
    return ax, image


def point(ax, y, mean, low, high, color, filled=True, marker='o'):
    line = ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt=marker, color=color,
                       mfc=color if filled else 'white', mec=color, ms=5, capsize=3, lw=1.2)
    # Check displayed points/intervals, not only source-table values.
    np.testing.assert_allclose(np.asarray(line.lines[0].get_xdata(), dtype=float), [mean])
    np.testing.assert_allclose(line.lines[2][0].get_segments()[0][:, 0], [low, high])
    return line


def era5():
    # The existing ERA5 presentation uses 90-150E, 10-60N. Expand only the
    # displayed map; the validated EA scalar series and saved analyses stay fixed.
    with xr.open_dataset(ANALYSIS/'era5_humidity_followup_20260910/era5_monthly_subset.nc') as source:
        ds = source[['t2m', 'd2m', 'lsm']].load()
    temperature = ds.t2m.values.astype(float)
    rh = rh_from_dewpoint(temperature, ds.d2m.values)
    tw = stull(temperature-273.15, rh, extrapolate=True).mean(axis=1)
    lat, lon, years = (ds[k].values for k in ('lat', 'lon', 'year'))
    mask = ds.lsm.values > .5
    summary = [r for r in table('era5_summary.csv') if r['mask'] == 'EA_land' and r['metric'] == 'tw']
    series = [r for r in table('era5_series.csv') if r['mask'] == 'EA_land' and r['metric'] == 'tw']
    fig = plt.figure(figsize=(11.8, 3.75))
    fig.subplots_adjust(left=.06, right=.99, top=.90, bottom=.17)
    grid = fig.add_gridspec(1, 2, width_ratios=[2, 1.1], wspace=.47)
    map_grid = grid[0, 0].subgridspec(1, 2, wspace=.23)
    map_axes = []
    for i, (first, last) in enumerate([(1999, 2011), (2011, 2023)]):
        use = (years >= first) & (years <= last)
        slope, pvalues = ols_beta(years[use], tw[use])
        with xr.open_dataset(HERE/'era5_trend_maps.nc') as checked:
            restored = xr.DataArray(slope, coords={'lat':lat,'lon':lon}, dims=('lat','lon')).sel(lat=checked.lat, lon=checked.lon)
            np.testing.assert_allclose(restored, checked.tw.sel(period=f'{first}-{last}'), atol=1e-12)
        ax, image = map_ax(fig, map_grid[0, i], lat, lon, np.where(mask, slope*10, np.nan),
                           f'{chr(97+i)}  JJA {first}-{last}', 1.5, i == 0, pvalues)
        map_axes.append(ax)
    fig.canvas.draw()
    pos = map_axes[-1].get_position()
    cax = fig.add_axes([pos.x1+.008, pos.y0, .012, pos.height])
    cb = fig.colorbar(image, cax=cax, ticks=[-1.5,-.75,0,.75,1.5], extend='both')
    cb.ax.set_title('[°C decade$^{-1}$]', fontsize=8, pad=8)
    cb.ax.tick_params(labelsize=9, length=2.5)
    ax = fig.add_subplot(grid[0, 1])
    pos_ts = ax.get_position()
    ax.set_position([pos_ts.x0, pos.y0, pos_ts.width, pos.height])
    years = np.array([int(r['year']) for r in series])
    values = np.array([float(r['value']) for r in series])
    ax.plot(years, values, color='#111111', marker='o', ms=2.8, lw=1)
    for first, last, color, linestyle in [(1999, 2011, '.45', '--'), (2011, 2023, '#111111', '-')]:
        selected = (years >= first) & (years <= last)
        row, = [r for r in summary if r['period'] == f'{first}-{last}']
        slope = float(row['slope_per_year'])
        ax.plot(years[selected], values[selected].mean()+slope*(years[selected]-years[selected].mean()),
                color=color, ls=linestyle, lw=1.7, label=f'{first}-{last}')
    ax.set(ylabel=r'$T_w$ [°C]', xlabel='Year')
    ax.set_title('c  EA land mean', loc='left', weight='bold', fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    save(fig, 'era5_tw_diagnostic')
    CHECKS['era5_display'] = dict(extent=[90,150,10,60], preserved_EA_trends=True,
                                stippling='OLS p<0.05; every fourth native cell',
                                outside_fit_monthly_land=int((~stull_valid(temperature-273.15,rh))[...,mask].sum()))
    ds.close()


def grims():
    root = ANALYSIS/'research_reanalysis_20260921/01_data_qc/grims_cache'
    maps, display_qc = {}, {}
    with xr.open_dataset(HERE/'grims_annual.nc') as checked:
        for case in ('CTRLNS', *COLORS):
            fields = {k: [] for k in ('tas','huss','tw')}
            for year in range(2015,2035):
                with np.load(root/case/f'{year}.npz') as raw:
                    lat, lon, land = (raw[k].copy() for k in ('lat','lon','land'))
                    t, q, p = (raw[k][5:8].astype(float) for k in ('tas','huss','sp'))
                    fields['tas'].append(t.mean(axis=0))
                    fields['huss'].append(q.mean(axis=0)*1000)
                    view = ((lat[:,None]>=10)&(lat[:,None]<=63)&(lon[None,:]>=60)&(lon[None,:]<=168)&land.astype(bool))
                    rh = rh_from_tq(t[:,view],q[:,view],p[:,view])
                    physical = (rh>=0)&(rh<=100)
                    monthly = np.full_like(rh,np.nan)
                    monthly[physical] = stull((t[:,view]-273.15)[physical],rh[physical],extrapolate=True)
                    annual = np.full(land.shape,np.nan)
                    annual[view] = monthly.mean(axis=0)
                    fields['tw'].append(annual)
                    display_qc.setdefault(case,dict(outside_fit_monthly_land=0,invalid_rh_monthly_land=0))
                    display_qc[case]['outside_fit_monthly_land'] += int((~stull_valid(t[:,view]-273.15,rh)).sum())
                    display_qc[case]['invalid_rh_monthly_land'] += int((~physical).sum())
            maps[case] = {k:np.stack(v) for k,v in fields.items()}
            for key, oldkey, offset in [('tas','t',273.15),('huss','q',0),('tw','tw',0)]:
                restored = xr.DataArray(maps[case][key],coords={'year':np.arange(2015,2035),'lat':lat,'lon':lon},dims=('year','lat','lon')).sel(lat=checked.lat,lon=checked.lon)
                np.testing.assert_allclose((restored-offset).values[...,checked.EA_land.values],checked[oldkey].sel(case=case).values[...,checked.EA_land.values],atol=1e-12)
    common = np.logical_and.reduce([np.isfinite(fields['tw']).all(axis=0) for fields in maps.values()])
    ea = view & (lat[:,None]>=20)&(lat[:,None]<=53)&(lon[None,:]>=95)&(lon[None,:]<=133)
    assert int(ea.sum()) == 274 and common[ea].all(), 'Display exclusions must not change EA-land results'
    for fields in maps.values():
        fields['tw'] = np.where(common,fields['tw'],np.nan)
    display_qc['fixed_display_land_cells'] = int(common.sum())
    display_qc['excluded_invalid_rh_cells'] = int((view & ~common).sum())
    reference = dict(lat=lat,lon=lon,land=land)
    legacy.COLORS.update(COLORS)
    legacy.ROWS['tw'] = (r'T$_w$','[°C]','Park_tw',np.linspace(-.6,.6,25),np.linspace(-.6,.6,5),True)
    fig, records = legacy.build_map(maps,reference,('tas','huss','tw'),tuple(COLORS))
    rows = [r for r in table('grims_summary.csv') if r['mask'] == 'EA_land']
    for rec in records:
        metric = {'tas':'t','huss':'q','tw':'tw'}[rec['metric']]
        row, = [r for r in rows if r['metric']==metric and r['contrast']==rec['case']+'-CTRLNS']
        np.testing.assert_allclose([rec['mean'],rec['mean']-rec['ci95_half'],rec['mean']+rec['ci95_half'],rec['p']],
                                   [float(row[k]) for k in ('difference','ci95_low','ci95_high','p')],atol=1e-10)
    CHECKS['grims_display'] = dict(extent=[60,168,10,63],original_map_renderer=True,
                                 preserved_regional_records=records,domain_qc=display_qc)
    save(fig, 'grims_tw_diagnostic')


def sensitivity():
    rows = [r for r in table('grims_summary.csv') if r['metric'] in ('tw', 'tw_pressure')]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5))
    cases = list(COLORS)
    for index, case in enumerate(cases):
        for metric, offset, color, marker in [('tw', -.12, '#222222', 'o'), ('tw_pressure', .12, '#3D7A85', 'D')]:
            row, = [r for r in rows if r['mask'] == 'EA_land' and r['contrast'] == case+'-CTRLNS' and r['metric'] == metric]
            point(axes[0], index+offset, float(row['difference']), float(row['ci95_low']),
                  float(row['ci95_high']), color, float(row['p']) < .05, marker)
        for mask, offset, color, marker in [('EA_land', -.14, '#222222', 'o'), ('common_fit', 0, '#3D7A85', 's'), ('lowland_p850', .14, '#A05F32', '^')]:
            row, = [r for r in rows if r['mask'] == mask and r['contrast'] == case+'-CTRLNS' and r['metric'] == 'tw']
            point(axes[1], index+offset, float(row['difference']), float(row['ci95_low']),
                  float(row['ci95_high']), color, float(row['p']) < .05, marker)
    for ax in axes:
        ax.set_yticks(range(4), ['Δ('+LABELS[c]+')' for c in cases]); ax.invert_yaxis()
        era_style.forest_base(ax,r'$\Delta T_w$ [°C]')
        ax.set_ylim(3.65,-.85)
    axes[0].set_title('a  Method', loc='left', fontsize=12, weight='bold')
    axes[1].set_title('b  Domain', loc='left', fontsize=12, weight='bold')
    for ax, items in zip(axes, [[('Stull','#222222','o'),('Normand','#3D7A85','D')],
                               [('Full','#222222','o'),('Common fit','#3D7A85','s'),('Lowland','#A05F32','^')]]):
        ax.legend([Line2D([],[],marker=m,color=c,lw=1,ms=5) for label,c,m in items],
                  [label for label,c,m in items],loc='lower center',bbox_to_anchor=(.5,1.05),
                  ncol=len(items),fontsize=9,frameon=False,columnspacing=1)
    fig.subplots_adjust(left=.13,right=.99,top=.78,bottom=.17,wspace=.45)
    save(fig, 'tw_sensitivity')


def ramip():
    rows = [r for r in table('ramip_summary.csv') if r['mask'] == 'EA_land' and r['basis'] == 'monthly_OLS']
    means = [r for r in table('ramip_mmm.csv') if r['mask'] == 'EA_land' and r['basis'] == 'monthly_OLS']
    models = list(dict.fromkeys(r['model'] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.3), sharey=True)
    for ax, (metric, (label, unit)), letter in zip(axes, METRICS.items(), 'abc'):
        for index, model in enumerate(models):
            row, = [r for r in rows if r['model'] == model and r['metric'] == metric]
            artist = point(ax, index, float(row['difference'])*10, float(row['ci95_low'])*10,
                           float(row['ci95_high'])*10, plt.get_cmap('Set1')(index), True)
            artist.lines[0].set_markeredgecolor('black')
            for bar in (*artist.lines[1],*artist.lines[2]):
                bar.set_color('gray')
            for cap in artist.lines[1]:
                cap.set_markeredgecolor('gray')
        row, = [r for r in means if r['metric'] == metric]
        point(ax, 10, float(row['mean'])*10, float(row['ci95_low'])*10,
              float(row['ci95_high'])*10, '#222222', False, 'D')
        era_style.forest_base(ax,f'{unit} decade$^{{-1}}$')
        ax.set_title(f'{letter}  {label}',loc='left',fontsize=12,weight='bold')
    axes[0].set_yticks(list(range(9))+[10], models+['MMM'])
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.19, top=.91, bottom=.15, wspace=.25)
    save(fig, 'ramip_tw_diagnostic')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--without-ramip', action='store_true')
    args = parser.parse_args()
    protected = {str(p):sha256(p) for p in [*HERE.glob('*.nc'),*HERE.glob('*.csv'),HERE/'method_contract.json']}
    era5(); grims(); sensitivity()
    if not args.without_ramip:
        ramip()
    with PdfPages(HERE/'monthly_tw_exploration.pdf') as pdf:
        for fig in FIGURES:
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
    ASSETS.append(dict(path='monthly_tw_exploration.pdf', sha256=sha256(HERE/'monthly_tw_exploration.pdf')))
    assert protected == {p:sha256(Path(p)) for p in protected}
    (HERE/'figure_validation.json').write_text(json.dumps(dict(status='PASS', point_and_interval_checks=True,
        includes_ramip=not args.without_ramip, no_overall_titles_or_embedded_captions=True,
        palette='Park Fig. 2 warm branch; positive Tw yellow-orange-red, negative brown',
        protected_analysis_sha256=protected, checks=CHECKS, outputs=ASSETS), indent=2)+'\n')
    print('Saved exploratory figures and PDF; plotted intervals checked against saved tables')


era_style = legacy.load_module(ANALYSIS/'era5_moistening_presentation_20260929/render.py', 'existing_era5_style')


if __name__ == '__main__':
    main()

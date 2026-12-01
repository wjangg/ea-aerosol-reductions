#!/usr/bin/env python
"""Surface saturation and vertical structure; all outputs stay in this directory."""
from pathlib import Path
import argparse
import csv
import json
import sys
import warnings

import numpy as np
from netCDF4 import Dataset
from scipy import stats
import statsmodels.api as sm

from extract_era5 import HERE, YEARS, MONTHS, EXTENT, floats

sys.path.insert(0, str(HERE.parent / 'part1_compound'))
import stagem_common as sc
from fig_part1_cc_scaling import decomp as legacy_decomp

EPSILON = 0.622
WINDOWS = {
    'primary': ((1999, 2011), (2011, 2023)),
    'early_excludes_2011': ((1999, 2010), (2011, 2023)),
    'late_excludes_2011': ((1999, 2011), (2012, 2023)),
    'both_exclude_2011': ((1999, 2010), (2012, 2023)),
}
P1, P2 = WINDOWS['primary']
UNITS = {'t2m': 'K', 'q2m': 'g/kg', 'qsat': 'g/kg', 'rh': '%',
         'rh_canonical': '%', 'rh_qratio': '%', 'deficit': 'g/kg',
         'sp': 'hPa', 'sst': 'K', 'q925': 'g/kg', 'q850': 'g/kg',
         'tcwv': 'kg/m2', 'q_anomaly': 'g/kg', 'q_cf_anomaly': 'g/kg',
         'temperature_part': 'g/kg', 'pressure_part': 'g/kg', 'rh_remainder': 'g/kg'}
RELATIVE = {'q2m', 'qsat', 'deficit', 'q925', 'q850', 'tcwv'}
CHANGE_UNITS = {**UNITS, **{v: 'pp' for v in ('rh', 'rh_canonical', 'rh_qratio')}}


def esat(temperature):
    """Bolton liquid-water saturation vapour pressure, Pa; matches canonical q2m."""
    tc = np.asarray(temperature) - 273.15
    return 611.2 * np.exp(17.67 * tc / (tc + 243.5))


def q_from_e(e, pressure):
    return EPSILON * e / (pressure - (1 - EPSILON) * e)


def e_from_q(q, pressure):
    return q * pressure / (EPSILON + (1 - EPSILON) * q)


def select(years, window):
    return (years >= window[0]) & (years <= window[1])


def counterfactual(q, temperature, pressure, years=YEARS):
    """Fixed P1 calendar-month vapour-pressure RH; exact centred decomposition."""
    k = select(years, P1)
    rh = e_from_q(q, pressure) / esat(temperature)
    r0, p0 = rh[k].mean(axis=0), pressure[k].mean(axis=0)
    q_t = q_from_e(r0 * esat(temperature), p0)
    q_tp = q_from_e(r0 * esat(temperature), pressure)
    centre = lambda x: x - x[k].mean(axis=0)
    return {
        'q_anomaly': centre(q), 'q_cf_anomaly': centre(q_tp),
        'temperature_part': centre(q_t), 'pressure_part': centre(q_tp-q_t),
        'rh_remainder': centre(q-q_tp),
    }


def weighted_mean(a, weights):
    valid = np.isfinite(a)
    numerator = np.sum(np.where(valid, a, 0.) * weights, axis=(-2, -1))
    denominator = np.sum(valid * weights, axis=(-2, -1))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=denominator > 0)


def mean_contrast(a, b, overlap=0):
    """95% Welch contrast; a,b are disjoint contributions to equal overlapping windows.

    With one shared year and 13 observations in each original window, a and b
    each contain 12 years. The overlapping-window difference is 12/13 times
    their difference. Annual independence remains an assumption.
    """
    n1, n2 = len(a), len(b)
    if overlap:
        assert n1 == n2
    scale = n1 / (n1 + overlap) if overlap else 1.
    delta = (np.mean(b, axis=0) - np.mean(a, axis=0)) * scale
    v1, v2 = np.var(a, axis=0, ddof=1)/n1, np.var(b, axis=0, ddof=1)/n2
    with np.errstate(invalid='ignore', divide='ignore'):
        se = np.sqrt(v1+v2) * scale
        df = (v1+v2)**2 / (v1**2/(n1-1) + v2**2/(n2-1))
        critical = stats.t.ppf(0.975, df)
        p = 2 * stats.t.sf(np.abs(delta/se), df)
    return delta, delta-critical*se, delta+critical*se, p


def contrast_for_windows(a, years, w1, w2):
    k1, k2 = select(years, w1), select(years, w2)
    overlap = int((k1 & k2).sum())
    if overlap:
        assert k1.sum() == k2.sum(), 'Unequal overlapping windows need general covariance handling'
    return mean_contrast(a[k1 & ~k2], a[k2 & ~k1], overlap)


def slope_summary(years, a):
    fit = stats.linregress(years, a)
    critical = stats.t.ppf(0.975, len(years)-2)
    design = sm.add_constant(years-years.mean())
    robust = sm.OLS(a, design).fit(cov_type='HAC',
                                 cov_kwds={'maxlags': 2, 'use_correction': True}, use_t=True)
    ci = robust.conf_int()[1]
    return {'slope': fit.slope, 'ols_p': fit.pvalue,
            'ols_low': fit.slope-critical*fit.stderr,
            'ols_high': fit.slope+critical*fit.stderr,
            'hac2_p': robust.pvalues[1], 'hac2_low': ci[0], 'hac2_high': ci[1]}


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def regions(lat, lon, lsm, valid925):
    lat2, lon2 = np.meshgrid(lat, lon, indexing='ij')
    box = lambda s, n, w, e: (lat2 >= s) & (lat2 <= n) & (lon2 >= w) & (lon2 <= e)
    ea = box(20, 53, 95, 133)
    return {'EA_land': ea & (lsm > .5),
            'EA_land_common925': ea & (lsm > .5) & valid925,
            'EA_ocean': ea & (lsm <= .5),
            'SCS_ocean': box(10, 22, 105, 120) & (lsm <= .5),
            'WNP_ocean': box(15, 35, 125, 150) & (lsm <= .5)}


def load_fields():
    with Dataset(HERE / 'era5_monthly_subset.nc') as ds:
        assert ds.complete == 1
        lat, lon, lsm = (floats(ds[x][:]) for x in ('lat', 'lon', 'lsm'))
        q, t, p, td, canonical_rh = (floats(ds[x][:]) for x in ('q2m', 't2m', 'sp', 'd2m', 'rh2m_canonical'))
        qs = q_from_e(esat(t), p)
        rh = e_from_q(q, p) / esat(t)
        q_dewpoint = q_from_e(esat(td), p)
        diagnostics = {
            'canonical_q_minus_dewpoint_q_max_gkg': float(np.max(np.abs(q-q_dewpoint))*1000),
            'rh_minus_canonical_max_pp': float(np.max(np.abs(rh-canonical_rh))*100),
            'rh_minus_canonical_mean_pp': float(np.mean(rh-canonical_rh)*100),
            'q_over_qs_minus_rh_max_pp': float(np.max(np.abs(q/qs-rh))*100),
            'monthly_rh_above_100pct_fraction': float(np.mean(rh > 1)),
        }
        assert diagnostics['canonical_q_minus_dewpoint_q_max_gkg'] < 2e-5
        valid925, valid850 = np.all(p >= 92500, axis=(0, 1)), np.all(p >= 85000, axis=(0, 1))
        monthly = {'t2m': t, 'q2m': q*1000, 'qsat': qs*1000,
                   'rh': rh*100, 'rh_canonical': canonical_rh*100, 'rh_qratio': q/qs*100,
                   'deficit': (qs-q)*1000, 'sp': p/100,
                   **{key: value*1000 for key, value in counterfactual(q, t, p).items()}}
        for variable in ('q925', 'q850', 'tcwv', 'sst'):
            monthly[variable] = floats(ds[variable][:]) * (1000 if variable.startswith('q') else 1)
        monthly['q925'] = np.where(valid925, monthly['q925'], np.nan)
        monthly['q850'] = np.where(valid850, monthly['q850'], np.nan)
        # Finite SST in lakes/mixed coastal land cells is not an EA-land SST.
        monthly['sst'] = np.where(lsm <= .5, monthly['sst'], np.nan)
    diagnostics['counterfactual_closure_max_gkg'] = float(np.max(np.abs(
        monthly['q_anomaly']-monthly['temperature_part']-monthly['pressure_part']-monthly['rh_remainder'])))
    assert diagnostics['counterfactual_closure_max_gkg'] < 1e-10
    # Means of monthly derived quantities, not derivations from seasonal means.
    annual = {key: value.mean(axis=1) for key, value in monthly.items()}
    ea = regions(lat, lon, lsm, valid925)['EA_land']
    weights = np.cos(np.deg2rad(lat))[:, None] * ea
    diagnostics['EA_land_cells'] = int(ea.sum())
    diagnostics['EA_land_common925_cells'] = int((ea & valid925).sum())
    diagnostics['EA_land_common925_area_fraction'] = float((weights*valid925).sum()/weights.sum())
    diagnostics['qs_of_JJA_mean_minus_monthly_qs_EA_mean_gkg'] = float(weighted_mean(
        q_from_e(esat(t.mean(axis=1)), p.mean(axis=1))*1000-annual['qsat'], weights).mean())
    assert diagnostics['EA_land_cells'] == 15834
    del monthly
    return annual, lat, lon, lsm, valid925, valid850, diagnostics


def save_annual(fields, lat, lon, lsm, valid925, valid850):
    with Dataset(HERE / 'annual_diagnostics.nc', 'w') as ds:
        for name, values in [('year', YEARS), ('lat', lat), ('lon', lon)]:
            ds.createDimension(name, len(values))
            ds.createVariable(name, 'f8', (name,))[:] = values
        for name, values in [('lsm', lsm), ('valid925', valid925), ('valid850', valid850)]:
            ds.createVariable(name, 'f4', ('lat', 'lon'))[:] = values
        for name, values in fields.items():
            var = ds.createVariable(name, 'f8', ('year', 'lat', 'lon'), zlib=True, complevel=2)
            var[:] = values
            var.units = UNITS[name]
        ds.counterfactual_reference = '1999-2011 calendar-month RH and pressure, each grid cell'
        ds.notes = 'Derived from monthly mean inputs. Fixed terrain masks; native 0.25 degree.'


def compute_tables(fields, lat, lon, lsm, valid925):
    reg = regions(lat, lon, lsm, valid925)
    series_rows, summary_rows, mask_rows, series = [], [], [], {}
    for region, mask in reg.items():
        weights = mask * np.cos(np.deg2rad(lat))[:, None]
        series[region] = {}
        mask_rows.append({'region': region, 'cells': int(mask.sum()), 'cos_weight_sum': weights.sum()})
        for variable, values in fields.items():
            if variable == 'sst' and region.startswith('EA_land'):
                continue
            s = weighted_mean(values, weights)
            assert np.isfinite(s).all(), (region, variable)
            series[region][variable] = s
            n_cells = int(np.sum(mask & np.isfinite(values).all(axis=0)))
            for year, value in zip(YEARS, s):
                series_rows.append({'region': region, 'variable': variable, 'year': int(year),
                                    'value': value, 'unit': UNITS[variable], 'valid_cells': n_cells})
            for family, (w1, w2) in WINDOWS.items():
                k1, k2 = select(YEARS, w1), select(YEARS, w2)
                m1, m2 = s[k1].mean(), s[k2].mean()
                delta, low, high, p = contrast_for_windows(s, YEARS, w1, w2)
                assert np.isclose(delta, m2-m1, atol=1e-10)
                row = {'region': region, 'variable': variable, 'windows': family,
                       'P1': f'{w1[0]}-{w1[1]}', 'P2': f'{w2[0]}-{w2[1]}',
                       'unit': UNITS[variable], 'valid_cells': n_cells,
                       'change_unit': CHANGE_UNITS[variable],
                       'slope_unit': CHANGE_UNITS[variable]+'/year',
                       'P1_mean': m1, 'P2_mean': m2, 'mean_change': delta,
                       'change_low': low, 'change_high': high, 'change_p_independent_years': p,
                       'change_pct': 100*delta/m1 if variable in RELATIVE else ''}
                for tag, k in [('P1', k1), ('P2', k2)]:
                    row.update({f'{tag}_{key}': value for key, value in slope_summary(YEARS[k], s[k]).items()})
                    row[f'{tag}_slope_pct_per_year'] = row[f'{tag}_slope']/s[k].mean()*100 if variable in RELATIVE else ''
                summary_rows.append(row)
    write_csv(HERE / 'regional_annual_series.csv', series_rows)
    write_csv(HERE / 'regional_statistics.csv', summary_rows)
    write_csv(HERE / 'region_masks.csv', mask_rows)
    return series, summary_rows


def legacy_bridge(fields, lat, lon, lsm, valid925):
    mask = regions(lat, lon, lsm, valid925)['EA_land']
    w = np.where(mask, np.cos(np.deg2rad(lat))[:, None], 0.)
    rows = []
    for tag, window in [('P1', P1), ('P2', P2)]:
        k = select(YEARS, window)
        t, q, r = (fields[v][k] for v in ('t2m', 'q2m', 'rh_canonical'))
        bt, _ = sc.ols_beta(YEARS[k], t)
        bq, _ = sc.ols_beta(YEARS[k], q)
        br, _ = sc.ols_beta(YEARS[k], r)
        d = legacy_decomp(bt, bq, br, t.mean(0), q.mean(0), r.mean(0), w)
        rows.append({'window': tag, 'definition': 'canonical annual linear CC',
                     **d, 'temperature_share_pct': 100*d['th']/d['tot']})
    write_csv(HERE / 'legacy_cc_reproduction.csv', rows)
    assert abs(rows[1]['temperature_share_pct']-78.7) < .3
    return rows


def compute_maps(fields, lat, lon):
    maps = {}
    names = ('q2m', 'qsat', 'rh', 'deficit', 'q925', 'q850', 'tcwv', 'sst')
    with Dataset(HERE / 'change_maps.nc', 'w') as ds:
        for name, values in [('diagnostic', np.arange(3)), ('lat', lat), ('lon', lon)]:
            ds.createDimension(name, len(values))
            ds.createVariable(name, 'f8', (name,))[:] = values
        ds.diagnostic_order = 'P1_OLS_trend, P2_OLS_trend, P2_minus_P1_mean'
        ds.mean_difference_p_method = 'shared year cancels; Welch on unique years, annual independence'
        for name in names:
            values = fields[name]
            b1, p1 = sc.period_beta(YEARS, values, P1)
            b2, p2 = sc.period_beta(YEARS, values, P2)
            dm, _, _, pd = contrast_for_windows(values, YEARS, P1, P2)
            maps[name] = (np.stack([b1, b2, dm]), np.stack([p1, p2, pd]))
            for suffix, array in [('', maps[name][0]), ('_p', maps[name][1])]:
                v = ds.createVariable(name+suffix, 'f8', ('diagnostic', 'lat', 'lon'), zlib=True)
                v[:] = array
                v.units = CHANGE_UNITS[name] + ' (/year for trends)' if not suffix else '1'
    return maps


def save_figure(fig, name):
    for extension in ('png', 'pdf'):
        fig.savefig(HERE / f'{name}.{extension}', dpi=190, bbox_inches='tight')


def plot_surface(series, rows):
    import matplotlib.pyplot as plt
    s = series['EA_land']
    lookup = {r['variable']: r for r in rows if r['region'] == 'EA_land' and r['windows'] == 'primary'}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.4), layout='constrained')
    for ax, variable, title in zip(axes.flat[:3], ('q2m', 'qsat', 'rh'),
                                   ('Actual specific humidity', 'Saturation specific humidity at 2 m', 'Relative humidity')):
        ax.plot(YEARS, s[variable], 'o-', color='#333333', ms=3, lw=1)
        row = lookup[variable]
        for k, (window, color) in enumerate(((P1, '#2878b5'), (P2, '#c0392b'))):
            sel = select(YEARS, window)
            fit = stats.linregress(YEARS[sel], s[variable][sel])
            ax.plot(YEARS[sel], fit.intercept+fit.slope*YEARS[sel], color=color, lw=2)
            ax.text(.02, .97-.10*k, f'{window[0]}–{window[1]}: {fit.slope:+.4f} {CHANGE_UNITS[variable]}/yr',
                    transform=ax.transAxes, va='top', color=color, fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(UNITS[variable])
        ax.text(.02, .04, f'Mean change: {row["mean_change"]:+.3f} {CHANGE_UNITS[variable]}', transform=ax.transAxes, fontsize=8)
    ax = axes[1, 0]
    ax.plot(YEARS, s['q_anomaly'], 'o-', color='#333333', ms=3, label='Actual q')
    ax.plot(YEARS, s['q_cf_anomaly'], color='#a05a00', lw=2, label='Fixed baseline RH, varying T and p')
    ax.axhline(0, color='.7', lw=.7)
    ax.set_title('Actual and fixed-RH q anomalies', fontsize=11)
    ax.set_ylabel('g/kg; own 1999–2011 baseline')
    ax.legend(fontsize=8, loc='lower right')
    ax = axes[1, 1]
    ax.plot(YEARS, s['deficit'], 'o-', color='#75507b', ms=3)
    ax.set_title('Atmospheric saturation deficit: qs − q', fontsize=11)
    ax.set_ylabel('g/kg')
    ax.text(.02, .96, f'Mean change: {lookup["deficit"]["mean_change"]:+.3f} g/kg', transform=ax.transAxes, va='top', fontsize=8)
    ax = axes[1, 2]
    terms = ('temperature_part', 'pressure_part', 'rh_remainder')
    labels = ('Temperature', 'Pressure', 'RH / covariance remainder')
    colors = ('#d95f02', '#7570b3', '#1b9e77')
    for i, (term, label, color) in enumerate(zip(terms, labels, colors)):
        ax.bar(np.arange(2)+(i-1)*.22, [lookup[term][f'{p}_slope'] for p in ('P1', 'P2')],
               width=.2, color=color, label=label)
    ax.scatter([0, 1], [lookup['q2m'][f'{p}_slope'] for p in ('P1', 'P2')], marker='D', color='black', s=32, label='Actual q', zorder=5)
    ax.axhline(0, color='.4', lw=.8)
    ax.set_xticks([0, 1], ['1999–2011', '2011–2023'])
    ax.set_ylabel('g/kg/year')
    ax.set_title('Nonlinear diagnostic trend partition', fontsize=11)
    ax.legend(fontsize=7, loc='lower right')
    for i, ax in enumerate(axes.flat):
        ax.text(-.12, 1.02, chr(97+i), transform=ax.transAxes, fontweight='bold', fontsize=12)
        ax.grid(axis='y', alpha=.18)
        if i != 5:
            ax.set_xlim(1998.5, 2023.5)
            ax.axvline(2011, ls=':', lw=.8, color='.6')
    fig.suptitle('ERA5 JJA | East Asian land (20–53°N, 95–133°E)', fontsize=15)
    fig.supxlabel('Monthly-input diagnostics; RH reference is local P1 calendar-month climatology. Partition is not source attribution.', fontsize=8)
    save_figure(fig, 'fig01_surface_state')
    plt.close(fig)


def plot_maps(maps, lat, lon, names, titles, filename):
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    projection = ccrs.PlateCarree()
    fig, axes = plt.subplots(len(names), 3, figsize=(13, 3.35*len(names)),
                             subplot_kw={'projection': projection})
    for row, (name, label) in enumerate(zip(names, titles)):
        values, pvalues = maps[name]
        limtrend = float(np.nanquantile(np.abs(values[:2]), .98))
        limdiff = float(np.nanquantile(np.abs(values[2]), .98))
        for col, ax in enumerate(axes[row]):
            limit = limtrend if col < 2 else limdiff
            cf = ax.pcolormesh(lon, lat, values[col], cmap='BrBG', vmin=-limit, vmax=limit,
                               shading='auto', rasterized=True, transform=projection)
            sc.style_map_ax(ax, EXTENT)
            sc.draw_ea_box(ax)
            # Sparse native-grid significance markers are exploratory, not area fractions.
            lon_s, lat_s = np.meshgrid(lon[::4], lat[::4])
            k = pvalues[col, ::4, ::4] < .05
            ax.scatter(lon_s[k], lat_s[k], s=.8, color='black', alpha=.45, transform=projection)
            suffix = '/yr' if col < 2 else ''
            unit = 'percentage points' if name == 'rh' else UNITS[name]
            colorbar = fig.colorbar(cf, ax=ax, orientation='horizontal', pad=.12, shrink=.90, aspect=26)
            colorbar.set_label(f'{label} [{unit}{suffix}]', fontsize=8)
            colorbar.ax.tick_params(labelsize=7)
            ax.set_title(['1999–2011 trend', '2011–2023 trend', 'Later − earlier mean'][col], fontsize=10)
            ax.text(0, 1.03, chr(97+row*3+col), transform=ax.transAxes, fontweight='bold')
    fig.subplots_adjust(left=.04, right=.98, bottom=.06, top=.94, hspace=.28, wspace=.12)
    fig.suptitle('ERA5 JJA | '+('Surface thermodynamic changes' if names[0] == 'q2m' else 'Lower-tropospheric and column moistening'), fontsize=15)
    note = 'Dots: exploratory p < 0.05, no spatial multiplicity correction. Trend scales match within each row; mean-change scales differ.'
    if 'q925' in names:
        note += '\n925/850 hPa maps exclude cells below ground in any analysed monthly mean; white terrain masks differ by level.'
    fig.text(.5, .012, note, ha='center', fontsize=8)
    save_figure(fig, filename)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    fields, lat, lon, lsm, valid925, valid850, checks = load_fields()
    print('Derived thermodynamic fields and fixed terrain masks', flush=True)
    save_annual(fields, lat, lon, lsm, valid925, valid850)
    series, rows = compute_tables(fields, lat, lon, lsm, valid925)
    legacy = legacy_bridge(fields, lat, lon, lsm, valid925)
    checks['legacy_P2_temperature_share_pct'] = legacy[1]['temperature_share_pct']
    primary = {r['variable']: r for r in rows if r['region'] == 'EA_land' and r['windows'] == 'primary'}
    assert abs(primary['q2m']['mean_change']-.239) < .0006
    assert abs(primary['q2m']['P2_slope']-.0415) < .00005
    assert abs(primary['t2m']['P2_slope']-.0401) < .00005
    checks['canonical_q2m_change_gkg'] = primary['q2m']['mean_change']
    checks['canonical_q2m_P2_slope_gkg_per_year'] = primary['q2m']['P2_slope']
    maps = compute_maps(fields, lat, lon)
    (HERE / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n')
    if not args.no_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        sc.rcparams(plt)
        plot_surface(series, rows)
        plot_maps(maps, lat, lon, ('q2m', 'qsat', 'rh'),
                  ('Actual q2m', 'Saturation q2m', 'Relative humidity'), 'fig02_surface_patterns')
        plot_maps(maps, lat, lon, ('q925', 'q850', 'tcwv'),
                  ('Specific humidity at 925 hPa', 'Specific humidity at 850 hPa', 'Total column water vapour'), 'fig03_vertical_structure')
    for name in ('q2m', 'qsat', 'rh', 'deficit', 'temperature_part', 'pressure_part', 'rh_remainder', 'tcwv'):
        r = primary[name]
        print(f'{name:18s} delta={r["mean_change"]:+.6f} P2trend={r["P2_slope"]:+.6f} OLS p={r["P2_ols_p"]:.4f} HAC2 p={r["P2_hac2_p"]:.4f}', flush=True)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice')
        warnings.filterwarnings('ignore', message='Degrees of freedom <= 0 for slice')
        main()

"""Pure monthly-mean-input diagnostics. No file I/O or plotting side effects."""
import numpy as np
from scipy import stats
import statsmodels.api as sm

EARTH_RADIUS_M = 6_371_000.
TO_G_KG_DAY = 1000.*86400.


def stencil_mask(valid):
    valid = np.asarray(valid, bool)
    out = np.zeros_like(valid)
    out[..., 1:-1, 1:-1] = (valid[..., 1:-1, 1:-1] & valid[..., :-2, 1:-1]
        & valid[..., 2:, 1:-1] & valid[..., 1:-1, :-2] & valid[..., 1:-1, 2:])
    return out


def advection(q, u, v, lat, lon, cell_valid):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    for coord in (lat, lon):
        assert len(coord) >= 3 and np.isfinite(coord).all()
        assert np.all(np.diff(coord) > 0) or np.all(np.diff(coord) < 0)
    assert np.all(np.abs(lat) < 90)
    q = np.where(cell_valid, np.asarray(q, float), np.nan)
    assert q.shape[-2:] == (lat.size, lon.size)
    dphi = np.gradient(q, np.deg2rad(lat), axis=-2, edge_order=2)
    dlam = np.gradient(q, np.deg2rad(lon), axis=-1, edge_order=2)
    ah = -(np.asarray(u)*dlam/np.cos(np.deg2rad(lat))[:, None] + np.asarray(v)*dphi)/EARTH_RADIUS_M
    return np.where(stencil_mask(cell_valid), ah, np.nan)


def decompose(q, u, v, q0, u0, v0, lat, lon, cell_valid):
    args = lat, lon, cell_valid
    return {'Ah': advection(q, u, v, *args), 'A0': advection(q0, u0, v0, *args),
            'Aq': advection(q-q0, u0, v0, *args),
            'Av': advection(q0, u-u0, v-v0, *args),
            'Across': advection(q-q0, u-u0, v-v0, *args)}


def fixed_area_mean(field, lat, mask):
    field, mask = np.asarray(field), np.asarray(mask, bool)
    weights = np.cos(np.deg2rad(lat))[:, None]*mask
    assert weights.sum() > 0 and np.isfinite(field[..., mask]).all()
    return (np.where(mask, field, 0.)*weights).sum(axis=(-2, -1))/weights.sum()


def slope_summary(years, a):
    # Same definition as era5_humidity_followup_20260910/analyze_era5.py.
    fit = stats.linregress(years, a)
    critical = stats.t.ppf(.975, len(years)-2)
    design = sm.add_constant(years-np.mean(years))
    robust = sm.OLS(a, design).fit(cov_type='HAC',
        cov_kwds={'maxlags': 2, 'use_correction': True}, use_t=True)
    ci = robust.conf_int()[1]
    return dict(slope=fit.slope, ols_p=fit.pvalue,
                ols_low=fit.slope-critical*fit.stderr, ols_high=fit.slope+critical*fit.stderr,
                hac2_p=robust.pvalues[1], hac2_low=ci[0], hac2_high=ci[1])


def grid_slope(years, a):
    a = np.asarray(a, float)
    x = np.asarray(years, float)-np.mean(years)
    x = x.reshape((-1,)+(1,)*(a.ndim-1))
    sxx = np.sum(x*x, axis=0)
    slope = np.sum(x*a, axis=0)/sxx
    residual = a-a.mean(0)-x*slope
    se = np.sqrt(np.sum(residual**2, axis=0)/(len(years)-2)/sxx)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = 2*stats.t.sf(np.abs(slope/se), len(years)-2)
    return slope, p


def contrast_for_windows(a, years, w1, w2):
    # Shared years cancel exactly; reuse the existing disjoint Welch definition.
    k1 = (years >= w1[0]) & (years <= w1[1])
    k2 = (years >= w2[0]) & (years <= w2[1])
    overlap = int(np.sum(k1 & k2))
    if overlap:
        assert k1.sum() == k2.sum()
    a, b = np.asarray(a)[k1 & ~k2], np.asarray(a)[k2 & ~k1]
    n1, n2 = len(a), len(b)
    scale = n1/(n1+overlap) if overlap else 1.
    delta = (b.mean(0)-a.mean(0))*scale
    v1, v2 = a.var(0, ddof=1)/n1, b.var(0, ddof=1)/n2
    with np.errstate(invalid='ignore', divide='ignore'):
        se = np.sqrt(v1+v2)*scale
        df = (v1+v2)**2/(v1**2/(n1-1)+v2**2/(n2-1))
        critical = stats.t.ppf(.975, df)
        p = 2*stats.t.sf(np.abs(delta/se), df)
    return delta, delta-critical*se, delta+critical*se, p


def coarsen(field, lat, lon):
    """Contiguous 4x4 area-weighted blocks; discard incomplete final row/column."""
    field = np.asarray(field)
    ny, nx = len(lat)//4, len(lon)//4
    blocks = field[..., :ny*4, :nx*4].reshape(field.shape[:-2]+(ny, 4, nx, 4))
    weights = np.cos(np.deg2rad(lat[:ny*4])).reshape(ny, 4, 1, 1)
    coarse = np.sum(blocks*weights, axis=(-3, -1))/(4*np.sum(weights, axis=(-3, -1)))
    return coarse, np.asarray(lat[:ny*4]).reshape(ny, 4).mean(1), np.asarray(lon[:nx*4]).reshape(nx, 4).mean(1)


def coarse_valid(valid):
    valid = np.asarray(valid, bool)
    ny, nx = valid.shape[-2]//4, valid.shape[-1]//4
    return valid[..., :ny*4, :nx*4].reshape(valid.shape[:-2]+(ny, 4, nx, 4)).all(axis=(-3, -1))

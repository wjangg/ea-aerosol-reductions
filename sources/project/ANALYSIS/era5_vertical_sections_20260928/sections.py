"""Pure section averages. Each pressure/x retains one time-invariant sample."""
import numpy as np


def fixed_valid(q, sp, levels):
    q, sp = np.asarray(q), np.asarray(sp)
    assert q.ndim == 5 and sp.shape == q.shape[:2]+q.shape[-2:]
    return (np.isfinite(q) & np.isfinite(sp[:, :, None])
            & (sp[:, :, None] >= np.asarray(levels)[None, None, :, None, None]*100)).all((0, 1))


def common925(valid, levels):
    levels = np.asarray(levels)
    assert 925 in levels
    return np.asarray(valid)[levels <= 925].all(0)


def band_average(q_annual, valid, lat, lsm, axis):
    """Return q, coverage, valid-sample land fraction, whole-band land fraction.

    q: year/level/lat/lon in g/kg. EW collapses latitude with cosine weights;
    NS collapses longitude. No across-pressure comparison of identical area is
    implied unless the caller explicitly supplies a common-pressure mask.
    """
    q, valid = np.asarray(q_annual), np.asarray(valid, bool)
    assert q.shape[1:] == valid.shape
    assert axis in ('EW', 'NS')
    assert np.isfinite(q[:, valid]).all(), 'A valid sample cannot disappear in an individual year'
    weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], valid.shape[-2:])
    dim = -2 if axis == 'EW' else -1
    w = weights*valid
    denominator = w.sum(dim)
    numerator = (np.where(valid, q, 0.)*w).sum(dim)
    result = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    total = weights.sum(dim)
    coverage = denominator/total
    land = np.asarray(lsm) > .5
    land_fraction = np.divide((w*land).sum(dim), denominator,
        out=np.full_like(denominator, np.nan), where=denominator > 0)
    surface_land_fraction = (weights*land).sum(dim)/total
    return result, coverage, land_fraction, surface_land_fraction

"""Monthly-state wet-bulb diagnostics. Temperatures are not daily extremes."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path.insert(0, str(ANALYSIS/'research_reanalysis_20260921/03_climate_response'))
sys.path.insert(0, str(ANALYSIS/'part1_compound'))
from climate_response import welch_difference, write_csv, provenance_scope, sha256
from stagem_common import ols_beta


def check_coordinates(reference, other, names):
    for name in names:
        if name in ('lat', 'lon'):
            np.testing.assert_allclose(reference[name], other[name], atol=1e-10, rtol=0)
        else:
            np.testing.assert_array_equal(reference[name], other[name])


def esat(temperature_k):
    tc = np.asarray(temperature_k, dtype=float)-273.15
    return 611.2*np.exp(17.67*tc/(tc+243.5))


def rh_from_tq(temperature_k, q_kgkg, pressure_pa):
    t, q, p = np.broadcast_arrays(np.asarray(temperature_k, float),
                                  np.asarray(q_kgkg, float), np.asarray(pressure_pa, float))
    if not (np.isfinite(t).all() and np.isfinite(q).all() and np.isfinite(p).all()):
        raise ValueError('nonfinite T/q/p')
    if np.any((t < 180) | (t > 340) | (q < 0) | (q > .1) | (p < 30000) | (p > 110000)):
        raise ValueError('check K, kg/kg and Pa input units/ranges')
    return 100.*q*p/(.622+.378*q)/esat(t)


def rh_from_dewpoint(temperature_k, dewpoint_k):
    t, td = np.broadcast_arrays(np.asarray(temperature_k, float), np.asarray(dewpoint_k, float))
    if not (np.isfinite(t).all() and np.isfinite(td).all()):
        raise ValueError('nonfinite T/dewpoint')
    return 100.*esat(td)/esat(t)


def stull_valid(temperature_c, rh_percent):
    t, rh = np.broadcast_arrays(temperature_c, rh_percent)
    # Rectangular published bounds. Cold/dry corner still needs separate inspection.
    return np.isfinite(t) & np.isfinite(rh) & (t >= -20) & (t <= 50) & (rh >= 5) & (rh <= 99)


def stull(temperature_c, rh_percent, *, extrapolate=False):
    """Stull (2011) Eq. 1. No clipping; explicit flag required outside fit bounds."""
    t, rh = np.broadcast_arrays(np.asarray(temperature_c, float), np.asarray(rh_percent, float))
    if not (np.isfinite(t).all() and np.isfinite(rh).all()):
        raise ValueError('nonfinite T/RH')
    if np.any((rh < 0) | (rh > 100) | (t < -100) | (t > 70)):
        raise ValueError('check Celsius and RH percent input units/ranges')
    if not extrapolate and not stull_valid(t, rh).all():
        raise ValueError('outside Stull published T/RH bounds')
    return (t*np.arctan(.151977*np.sqrt(rh+8.313659)) + np.arctan(t+rh)
            - np.arctan(rh-1.676331) + .00391838*rh**1.5*np.arctan(.023101*rh)-4.686035)


def area_mean(values, lat, mask):
    """Fixed cos-latitude mask. Missing selected values are errors, not new masks."""
    a, mask = np.asarray(values, float), np.asarray(mask, bool)
    if a.shape[-2:] != mask.shape or len(lat) != mask.shape[0] or not mask.any():
        raise ValueError('field/latitude/nonempty mask dimensions disagree')
    if not np.isfinite(a[..., mask]).all():
        raise ValueError('missing selected cells would change the analysis mask')
    w = np.cos(np.deg2rad(lat))[:, None]*mask
    if np.any(w[mask] <= 0):
        raise ValueError('nonpositive selected weights')
    return np.sum(np.where(mask, a, 0.)*w, axis=(-2, -1))/w.sum()


def jja_mean(values, months, axis):
    if list(months) != [6, 7, 8] or np.shape(values)[axis] != 3:
        raise ValueError('expected ordered June, July, August')
    return np.mean(values, axis=axis)

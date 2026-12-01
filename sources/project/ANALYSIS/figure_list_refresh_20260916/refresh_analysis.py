"""Shared calculations for the 2026-09-16 figure-list refresh."""

import numpy as np
from scipy import stats


def jja_mean(months):
    return np.mean(np.asarray(months, float), axis=0)


def period_mean(months, days):
    return np.average(np.asarray(months, float), axis=0, weights=np.asarray(days, float))


def derived_grims_fields(raw):
    return {
        "tas": np.asarray(raw["tas"], float),
        "huss": np.asarray(raw["huss"], float) * 1e3,
        "swnet": np.asarray(raw["rsds"], float) - np.asarray(raw["rsus"], float),
        "lwnet": np.asarray(raw["rlds"], float) - np.asarray(raw["rlus"], float),
        "hfss": np.asarray(raw["hfss"], float),
        "hfls": np.asarray(raw["hfls"], float),
    }


def area_mean(field, weights, mask):
    field = np.asarray(field, float)
    weights = np.asarray(weights, float)
    mask = np.asarray(mask, bool)
    return float(np.sum(field[mask] * weights[mask]) / np.sum(weights[mask]))


def to_nc_grid(field):
    field = np.asarray(field)
    return np.roll(field[..., ::-1, :], field.shape[-1] // 2, axis=-1)


def atmabs(toa, surface):
    return np.asarray(toa, float) - np.asarray(surface, float)


def relative_change(case, control):
    if control == 0:
        return None
    return 100.0 * (case / control - 1.0)


def grid_masks(lat, lon, land):
    lon2, lat2 = np.meshgrid(np.asarray(lon, float), np.asarray(lat, float))
    ea_all = (lat2 >= 20) & (lat2 <= 53) & (lon2 >= 95) & (lon2 <= 133)
    reduction = (lat2 >= 18.1) & (lat2 <= 54.9) & (lon2 >= 93.1) & (lon2 <= 134.9)
    return {
        "global": np.ones_like(ea_all),
        "ea_all": ea_all,
        "ea_land": ea_all & np.asarray(land, bool),
        "reduction": reduction,
    }


def welch_result(case, control):
    case = np.asarray(case, float)
    control = np.asarray(control, float)
    result = stats.ttest_ind(case, control, equal_var=False)
    interval = result.confidence_interval(0.95)
    return {
        "mean": float(case.mean() - control.mean()),
        "ci95_half": float((interval.high - interval.low) / 2),
        "p": float(result.pvalue),
        "t": float(result.statistic),
    }


def map_difference(case, control):
    result = stats.ttest_ind(case, control, axis=0, equal_var=False)
    mean = np.mean(case, axis=0) - np.mean(control, axis=0)
    return mean, np.nan_to_num(result.pvalue, nan=1.0)


def emission_check(actual, control, mask):
    actual = np.asarray(actual, float)
    control = np.asarray(control, float)
    mask = np.broadcast_to(np.asarray(mask, bool), actual.shape)
    return {
        "inside_mass_ratio": float(actual[mask].sum() / control[mask].sum()),
        "outside_changed_cells": int(np.count_nonzero(actual[~mask] != control[~mask])),
    }

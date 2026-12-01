"""Paired RAMIP figure statistics, without treating SD as a confidence interval."""
import re

import numpy as np
from scipy import stats


def pair_indices(model, control_members, case_members):
    control_members, case_members = list(control_members), list(case_members)

    def key(member):
        match = re.fullmatch(r'r(\d+)i(\d+)p(\d+)f(\d+)', member)
        if not match:
            raise ValueError(f'Invalid member ID: {member}')
        return tuple(int(value) for value in match.groups())

    for members in (control_members, case_members):
        if not members or len(members) != len(set(members)):
            raise ValueError('Member IDs must be nonempty and unique')
        for member in members:
            key(member)
    if model == 'EC-Earth3-AerChem':
        # This is the user-selected analysis convention, not a restart-identity claim.
        expected_c = {f'r{i}i1p1f1' for i in range(5, 15)}
        expected_e = {f'r{i}i1p1f1' for i in range(1, 11)}
        if set(control_members) != expected_c or set(case_members) != expected_e:
            raise ValueError('EC-Earth member sets differ from the approved numeric mapping')
    elif set(control_members) != set(case_members):
        raise ValueError(f'{model}: unequal member IDs require an explicit pairing rule')
    control = sorted(range(len(control_members)), key=lambda i: key(control_members[i]))
    case = sorted(range(len(case_members)), key=lambda i: key(case_members[i]))
    return np.asarray(control), np.asarray(case)


def difference_summary(differences, axis=0):
    values = np.asarray(differences, dtype=np.float64)
    n = values.shape[axis]
    if n < 2:
        raise ValueError('At least two pairs are required for SD and a t-test')
    valid = np.isfinite(values).all(axis=axis)
    mean = values.mean(axis=axis)
    sd = values.std(axis=axis, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = mean / (sd / np.sqrt(n))
        p = 2 * stats.t.sf(np.abs(t), df=n - 1)
    p = np.where((sd == 0) & (mean == 0), 1., p)
    return dict(mean=np.where(valid, mean, np.nan), sd=np.where(valid, sd, np.nan),
                p=np.where(valid, p, np.nan), n=n)


def monthly_slopes(values, years, months):
    values = np.asarray(values, dtype=np.float64)
    years, months = np.asarray(years), np.asarray(months)
    if (not np.array_equal(years, np.arange(2035, 2050))
            or not np.array_equal(months, [6, 7, 8])
            or values.shape[:2] != (15, 3)):
        raise ValueError('Expected 2035–2049 with ordered June, July, August samples')
    time = (years[:, None] + (months[None, :] - 6) / 12.).ravel()
    centered_time = time - time.mean()
    flat = values.reshape((45,) + values.shape[2:])
    centered_values = flat - flat.mean(axis=0)
    weights = centered_time.reshape((-1,) + (1,) * (flat.ndim - 1))
    return np.sum(weights * centered_values, axis=0) / np.sum(centered_time ** 2)

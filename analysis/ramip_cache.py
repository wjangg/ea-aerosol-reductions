"""Build the 2015-2049 JJA member caches from a CMIP6Plus RAMIP mirror."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from netCDF4 import Dataset
import xarray as xr

from build_ensmean_ensemble import find_member_files, ramip_cfg
from compute_q2m_for_ramip import bolton_q2m

YEARS = np.arange(2015, 2050, dtype='i4')
MONTHS = np.array([6, 7, 8], dtype='i4')
VARIABLES = {'tas': 'K', 'hurs': '%', 'od550aer': '1', 'ps': 'Pa', 'q2m_derived': 'kg kg-1'}
PRESSURE_METHOD = 'tas + hurs + ps (Bolton 1980, p = ps same month/grid/member)'


def load_raw(model, experiment, member, variable):
    files = find_member_files(model, experiment, member, variable)
    if not files:
        raise FileNotFoundError(f'{model}/{experiment}/{member}/{variable}')
    def check_member(ds):
        identity = tuple(ds.attrs.get(k) for k in ('source_id', 'experiment_id', 'variant_label'))
        if identity != (model, experiment, member):
            raise ValueError(f'{ds.encoding.get("source")}: unexpected model/experiment/member {identity}')
        return ds

    with xr.open_mfdataset(files, combine='nested', concat_dim='time', join='exact',
                           data_vars='minimal', coords='minimal', compat='override',
                           preprocess=check_member) as ds:
        a = ds[variable].sel(time=slice('2015-01', '2049-12')).transpose('time', 'lat', 'lon')
        if a.attrs['units'] != VARIABLES[variable]:
            raise ValueError(f'{files[0]}: {variable} has units {a.attrs["units"]}')
        a = a.isel(time=a.time.dt.month.isin(MONTHS))
        stamps = (a.time.dt.year * 100 + a.time.dt.month).values
        expected = (YEARS[:, None] * 100 + MONTHS).ravel()
        np.testing.assert_array_equal(stamps, expected, err_msg=f'{model}/{member}/{variable}')
        shape = (len(YEARS), len(MONTHS), a.sizes['lat'], a.sizes['lon'])
        return a.values.astype('f4').reshape(shape), a.lat.values.copy(), a.lon.values.copy()


def write_cache(raw_root, cache_root, model, experiment, variables):
    """Compute q for each member before ensemble averaging. Publish only completed files."""
    ramip_cfg.RAMIP_ROOT_LOCAL = str(raw_root)
    members = ramip_cfg.members_of(model, experiment)
    directory = cache_root / model
    directory.mkdir(parents=True, exist_ok=True)
    fields = set(variables)
    if 'q2m_derived' in fields:
        fields.update(['tas', 'hurs', 'ps'])
    with TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary)
        sums, writers = {}, {}
        grids = {}
        with ExitStack() as streams:
            for j, member in enumerate(members):
                arrays = {}
                for v in sorted(fields - {'q2m_derived'}):
                    arrays[v], la, lo = load_raw(model, experiment, member, v)
                    lat, lon = grids.setdefault(v, (la, lo))
                    np.testing.assert_allclose(lat, la, atol=1e-5, rtol=0)
                    np.testing.assert_allclose(lon, lo, atol=1e-5, rtol=0)
                if 'q2m_derived' in fields:
                    # AEmon aerosol can use a different grid than APmon meteorology.
                    grids['q2m_derived'] = grids['tas']
                    for v in ('hurs', 'ps'):
                        for actual, expected in zip(grids[v], grids['tas']):
                            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
                    arrays['q2m_derived'] = bolton_q2m(arrays['tas'].astype(float),
                        arrays['hurs'].astype(float), arrays['ps'].astype(float)/100.).astype('f4')
                for v in variables:
                    if j == 0:
                        attrs = dict(model=model, experiment=experiment, variable=v,
                                     n_members=len(members), members=','.join(members), units=VARIABLES[v],
                                     baseline_window='2015-2049', season='JJA (6,7,8)')
                        if v == 'q2m_derived':
                            attrs['derived_from'] = PRESSURE_METHOD
                        lat, lon = grids[v]
                        for kind in ('ensemble', 'ensmean'):
                            path = stage / f'{experiment}_{kind}_{v}_jja.nc'
                            nc = streams.enter_context(Dataset(path, 'w'))
                            nc.setncatts(attrs)
                            coordinates = {'year': YEARS, 'month': MONTHS, 'lat': lat, 'lon': lon}
                            if kind == 'ensemble':
                                coordinates = {'member': np.arange(len(members), dtype='i4'), **coordinates}
                            for name, coords in coordinates.items():
                                nc.createDimension(name, len(coords))
                                nc.createVariable(name, coords.dtype, (name,))[:] = coords
                            writer = nc.createVariable(v, 'f4', tuple(coordinates), zlib=True, complevel=4)
                            writer.units = VARIABLES[v]
                            writers[v, kind] = writer
                        sums[v] = np.zeros_like(arrays[v])
                    writers[v, 'ensemble'][j] = arrays[v]
                    sums[v] += arrays[v]
                print(f'{model} {experiment} {member} {" ".join(variables)}', flush=True)
            for v in variables:
                writers[v, 'ensmean'][:] = sums[v] / np.float32(len(members))
        for path in stage.iterdir():
            path.replace(directory / path.name)

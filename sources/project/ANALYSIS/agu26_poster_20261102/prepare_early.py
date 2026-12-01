"""Evaluate the manuscript ERA5 regression for 1999-2011 on Northern Hemisphere land."""
import importlib.util
import json
from pathlib import Path
import hashlib
import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
A = HERE.parent
SOURCE = A/'physical_units_figures_20261021/fig1'
LATER = A/'discussion_overview_20261028/global_globe'
OUT = HERE/'era5_northern_land_1999_2011.npz'
raw = Path('/geodata3/ginseng15/compound/jja')

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def prepare():
    spec=importlib.util.spec_from_file_location('paper_era5',SOURCE/'fig1_physical_preview.py')
    paper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    regional=SOURCE/'fig01_physical_trends.npz'
    latest=LATER/'era5_global_physical_trends.npz'
    assert digest(latest)==json.loads((LATER/'era5_global_validation.json').read_text())['output_sha256']
    with np.load(latest) as d:
        lat,lon,land=d['latitude'],d['longitude'],d['land'].astype(bool)
    region=np.load(regional)
    np.testing.assert_array_equal(region['periods'][0],(1999,2011))
    nh=np.flatnonzero(lat>=0)
    out=dict(latitude=lat[nh],longitude=lon,land=land[nh],period=np.array((1999,2011)))
    src_hash=json.loads((SOURCE/'fig01_provenance.json').read_text())['sources']
    for var,key,ref in [('t2m','t','bt1'),('q2m','q','bm1')]:
        path=raw/f'{var}_jja_monthly_1980-2023.nc'
        print(f'Checking {path}',flush=True)
        assert digest(path)==src_hash[var]['sha256']
        result=np.full((len(nh),len(lon)),np.nan)
        with xr.open_dataset(path) as ds:
            da=ds[var]
            np.testing.assert_array_equal(da.latitude,lat)
            np.testing.assert_array_equal(da.longitude,lon)
            for start in range(0,len(nh),50):
                end=min(len(nh),start+50)
                z,n=paper.physical_beta(da.isel(latitude=slice(start,end)).load(),var,(1999,2011))
                assert n==39
                result[start:end]=np.where(land[start:end],z,np.nan)
        ref_values=region[ref][nh]
        j=np.flatnonzero((lat[nh]>=10)&(lat[nh]<=63));i=np.flatnonzero((lon>=60)&(lon<=168))
        np.testing.assert_allclose(result[np.ix_(j,i)],ref_values[np.ix_(j,i)],atol=1e-10,rtol=0,equal_nan=True)
        use=np.isfinite(ref_values)
        result[use]=ref_values[use]
        out[key]=result
        print(f'{var}: manuscript values verified',flush=True)
    np.savez_compressed(OUT,**out)
    print(f'Validated {OUT}',flush=True)
if __name__=='__main__':
    prepare()

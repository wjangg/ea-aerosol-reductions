"""Extend the approved physical ERA5 trend calculation to all land grid cells."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import xarray as xr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
METHOD=ROOT/'ANALYSIS/physical_units_figures_20261021/fig1/fig1_physical_preview.py'
REFERENCE=ROOT/'ANALYSIS/physical_units_figures_20261021/fig1/fig01_physical_trends.npz'
RAW=Path('/geodata3/ginseng15/compound/jja')
LSM=Path('/metdata3/ginseng15/ERA5.landseamask.nc')
PERIOD=(2011,2023)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    spec=importlib.util.spec_from_file_location('approved_era5_physical',METHOD)
    method=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(method)
    with np.load(REFERENCE) as archive:
        old={k:archive[k] for k in archive.files}
    lat,lon=old['latitude'],old['longitude']
    with xr.open_dataset(LSM) as ds:
        land=ds['lsm'].squeeze().sel(latitude=lat,longitude=lon,method='nearest').values>.5
    output={'latitude':lat,'longitude':lon,'land':land,'period':np.array(PERIOD),
            't_units':'K decade-1','q_units':'g kg-1 decade-1'}
    provenance=json.loads((REFERENCE.parent/'fig01_provenance.json').read_text())
    sources={}
    checks=[]
    for variable,key,oldkey,unit in [('t2m','t','bt2','K'),('q2m','q','bm2','kg kg-1')]:
        path=RAW/f'{variable}_jja_monthly_1980-2023.nc'
        digest=sha(path)
        assert digest==provenance['sources'][variable]['sha256']
        stat=path.stat()
        sources[str(path)]={'sha256':digest,'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
        result=np.full((len(lat),len(lon)),np.nan)
        with xr.open_dataset(path) as ds:
            da=ds[variable]
            assert da.attrs['units']==unit
            np.testing.assert_array_equal(da.latitude,lat)
            np.testing.assert_array_equal(da.longitude,lon)
            for start in range(0,len(lat),96):
                end=min(start+96,len(lat))
                window=da.isel(latitude=slice(start,end)).load()
                beta,count=method.physical_beta(window,variable,PERIOD)
                assert count==39
                result[start:end]=np.where(land[start:end],beta,np.nan)
                print(f'{variable}: latitude rows {start}-{end} of {len(lat)}',flush=True)
        use=np.isfinite(old[oldkey])
        error=float(np.max(np.abs(result[use]-old[oldkey][use])))
        np.testing.assert_allclose(result[use],old[oldkey][use],rtol=0,atol=1e-10)
        j=np.flatnonzero((lat>=10)&(lat<=63))
        i=np.flatnonzero((lon>=60)&(lon<=168))
        np.testing.assert_array_equal(np.isfinite(result[np.ix_(j,i)]),
                                      np.isfinite(old[oldkey][np.ix_(j,i)]))
        # Retain the approved regional values bit-for-bit after verifying recomputation.
        result[use]=old[oldkey][use]
        output[key]=result
        checks.append({'variable':variable,'regional_max_abs_error_before_restore':error,
                       'regional_values_exactly_preserved':True,'finite_cells':int(np.isfinite(result).sum()),
                       'additional_cells':int(np.sum(np.isfinite(result)&~use))})
        current=path.stat()
        assert (current.st_size,current.st_mtime_ns)==(stat.st_size,stat.st_mtime_ns)
    target=HERE/'era5_global_physical_trends.npz'
    np.savez_compressed(target,**output)
    report={'status':'PASS','method':'existing physical monthly-anomaly OLS',
            'period':list(PERIOD),'monthly_samples':39,'climatology_years':[1980,2023],
            'variance_normalization':False,'land_threshold':.5,'source_data_modified':False,
            'sources':sources,'mask':{'path':str(LSM),'sha256':sha(LSM)},
            'approved_method':{'path':str(METHOD),'sha256':sha(METHOD)},
            'reference':{'path':str(REFERENCE),'sha256':sha(REFERENCE)},
            'checks':checks,'output_sha256':sha(target)}
    (HERE/'era5_global_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: global land trends calculated; approved EA values preserved exactly.',flush=True)


if __name__=='__main__':main()

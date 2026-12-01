"""Prepare the five poster response maps from the manuscript's monthly archive."""
import json
from pathlib import Path
import numpy as np
from render import MODEL, base

CASES=('CO2','BCSO2','BCSO2_SST','BC','SO2')
HERE=Path(__file__).resolve().parent

def prepare():
    entries=json.loads((MODEL/'01_data_qc/grims_cache_index.json').read_text())['entries']
    means={}
    ref=None
    for case in ('CTRLNS',*CASES):
        years=sorted([r for r in entries if r['experiment']==case],key=lambda r:r['year'])
        assert [r['year'] for r in years]==list(range(2015,2035))
        annual=[]
        for row in years:
            assert row['status']=='CREATED'
            with np.load(row['path']) as d:
                meta=json.loads(str(d['metadata_json']))
                assert meta['experiment']==case and meta['year']==row['year']
                assert meta['variables']['huss']['units']=='kg kg-1' and meta['variables']['tas']['units']=='K'
                if ref is None:
                    ref={k:d[k].copy() for k in ['lat','lon','land']}
                for k in ref: np.testing.assert_array_equal(d[k],ref[k])
                idx=np.isin(d['months'],[6,7,8]); assert idx.sum()==3
                annual.append(np.stack([d['tas'][idx].astype(float).mean(axis=0),
                                        (1000*d['huss'][idx].astype(float)).mean(axis=0)]))
        means[case]=np.mean(annual,axis=0)
    result={case:means[case]-means['CTRLNS'] for case in CASES}
    lat,lon=ref['lat'],ref['lon']
    mask=ref['land'].astype(bool)&((lat>=20)&(lat<=53))[:,None]&(lon>=95)&(lon<=133)
    assert mask.sum()==274
    wt=np.broadcast_to(np.cos(np.radians(lat))[:,None],mask.shape)[mask]
    rows=base.summary_rows()
    for case in CASES:
        for i,k in enumerate(('tas','huss')):
            m=np.average(result[case][i][mask],weights=wt)
            np.testing.assert_allclose(m,float(rows[k,case+'-CTRLNS']['difference']),rtol=0,atol=1e-9)
    with np.load(base.HERE/'plot_fields.npz') as old:
        np.testing.assert_allclose(result['BCSO2'],np.stack([old['t'],old['q']]),rtol=0,atol=1e-9)
    np.savez_compressed(HERE/'grims_five_cases_2015_2034.npz',**result,**ref)
    print('Five experiments, 20 JJA seasons each. All ten EA land means match the manuscript data.',flush=True)
if __name__=='__main__': prepare()

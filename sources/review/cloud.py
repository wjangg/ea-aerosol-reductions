import json,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
from scipy.stats import ttest_ind
root=Path('/home/ginseng15/GRIMs_fixedSST/ANALYSIS')
manifest=json.loads((root/'evpr_moistening_20261103/source_manifest.json').read_text())
with np.load(root/'research_reanalysis_20260921/01_data_qc/grims_cache/CTRLNS/2015.npz') as grid:
 lat,lon,land=grid['lat'],grid['lon'],grid['land'];mask=land&((lat>=20)&(lat<=53))[:,None]&((lon>=95)&(lon<=133))[None,:];w=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],mask.shape)[mask]
assert mask.sum()==274
data=defaultdict(list)
for s in manifest['sources']:
 with Dataset(s['path']) as d:
  np.testing.assert_allclose(d['lat'][:],lat,atol=.0001)
  np.testing.assert_allclose(d['lon'][:],lon,atol=.0001)
  for key in ('tcld','lcld','huss'):
   v=d[key][0][mask]; assert not np.ma.getmaskarray(v).any(); v=np.asarray(v,dtype=float);assert np.isfinite(v).all()
   if key!='huss': assert d[key].units=='%' and v.min()>=0 and v.max()<=100.01
   data[s['experiment'],s['year'],key].append((s['month'],np.average(v,weights=w)))
def series(case,key):
 rows=[sorted(data[case,yr,key]) for yr in range(2015,2035)];assert all([m for m,_ in row]==[6,7,8] for row in rows)
 return np.mean([[v for _,v in row] for row in rows],axis=1)
o={}
for key in ('tcld','lcld','huss'):
 o[key]={}
 for case in ('CO2','BCSO2','BCSO2_SST','BC','SO2'):
  a,b=[series(c,key) for c in (case,'CTRLNS')]; diff=a.mean()-b.mean();t=ttest_ind(a,b,equal_var=False);ci=t.confidence_interval()
  o[key][case]=[diff,ci.low,ci.high,t.pvalue]
  if case in ('SO2','BC') and key=='huss': assert round(diff*1000,3)=={'BC':-.017,'SO2':.063}[case]
Path('/tmp/agu-lee-review-mjnI5n8A/cloud.json').write_text(json.dumps(o));print(o)

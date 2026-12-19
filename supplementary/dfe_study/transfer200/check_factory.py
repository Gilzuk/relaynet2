"""Check Figures 7 and Tables 9–10 against counts, independently of the report generator."""
import numpy as np
import pandas as pd
from pathlib import Path
for file in ['factory_trials','factory_358','factory_46','ca02_trials','ca02_short_trials']:
 d=pd.read_csv(file+'.csv')
 route=file.startswith('ca02')
 cols=(['normalization'] if route else ['length','width','hz'])+['db','method']
 assert not d.duplicated(cols+['trial']).any()
 assert len(d)==(4800 if route else 28800 if file=='factory_46' else 14400)
 assert set(d.db)=={10,14,18} and set(d.method)=={'DFE','NN2soft','learned','equal'}
 assert d.dest_errors.between(0,7600).all()
 assert d.groupby(cols).size().eq(400 if file=='factory_46' else 200).all()
a=np.load('ca02_track.npz');b=np.load('ca02_subset.npz')
assert len(a['time'])==32234
for key in ('record','time','pos'):
 np.testing.assert_array_equal(a[key][np.linspace(0,32233,200,dtype=int)],b[key])
assert b['csi'].shape==(200,1024)
for method,total,worst,passes in [('DFE',3155,3149,199),('NN2soft',3690,3689,199),('learned',3825,3735,195)]:
 g=d[(d.method==method)&(d.db==14)]
 assert g[g.normalization=='unit'].dest_errors.sum()==0
 h=g[g.normalization=='common'].set_index('trial')
 assert h.power.idxmin()==h.dest_errors.idxmax()==32
 assert (h.dest_errors.sum(),h.dest_errors[32],(h.dest_errors<=7).sum())==(total,worst,passes)
x=pd.read_csv('factory_46.csv').query('trial>=200 and db==14')
rows=[]
for key,v in x.groupby(['length','hz']):
 p=v.pivot(index='trial',columns='method',values='dest_errors')
 e=p.NN2soft-p.DFE
 rows.append([round(p.DFE.mean()/7.6,3),round(p.NN2soft.mean()/7.6,3),(e<0).sum(),(e==0).sum(),(e>0).sum()])
assert rows==[[.242,.121,9,189,2],[.562,.607,5,188,7],[8.567,13.597,9,171,20],[.329,.199,10,190,0],[.691,.728,4,190,6],[6.657,13.104,5,168,27]]
print('Route selection and manuscript counts verified.')

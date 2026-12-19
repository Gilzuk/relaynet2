"""Audit the saved paired outcomes without rerunning channel simulations."""
import numpy as np
import pandas as pd
from scipy.stats import beta
d=pd.read_csv('nr_trials.csv')
assert len(d)==1600 and d.errors.between(0,1032).all()
assert d.end_fail.isin([0,1]).all() and d.crc_fail.isin([0,1]).all()
assert (d.crc_fail<=d.end_fail).all() and (d.errors.gt(0)==d.crc_fail).all()
rows=[]
for (scs,snr),g in d.groupby(['scs','snr']):
 p=g.pivot(index='trial',columns='neural',values='end_fail')
 assert p.shape==(200,2) and not p.isna().any().any() and list(p.index)==list(range(200))
 x=p[1]-p[0];n=len(x);k=(x!=0).sum()
 # abs(E[X]) <= Pr(X!=0), exact binomial one-sided upper limit
 bound=beta.ppf(.95,k+1,n-k) if k<n else 1
 rows.append([scs,snr,n,p[0].sum(),p[1].sum(),sum(x<0),sum(x==0),sum(x>0),100*x.mean(),100*bound])
r=pd.DataFrame(rows,columns='scs_kHz snr_dB trials base_fail neural_fail wins ties losses delta_pp upper_abs_delta_pp'.split())
s=pd.read_csv('summary.csv')
assert np.array_equal(r.iloc[:,[0,1,3,4,5,7]].values,s[['kHz','dB','end_bad_base','end_bad_nn','nn_wins','nn_losses']].values)
print(r.to_string(index=False));r.to_csv('paired_audit.csv',index=False)

"""Check FIR indexing, scoring and fading autocovariance."""
import memory, mobility
import numpy as np
import pandas as pd
from scipy.special import j0
from scipy.signal import lfilter
for L,T,x,w2,c,a,u,s in memory.draws(0):
    if not T:
        h=np.r_[1.,a[:,0]]
        np.testing.assert_allclose(u,lfilter(h/np.linalg.norm(h),[1],s),atol=1e-12)
    else:
        for i in [206,500,9999]:
            h=np.r_[1.,a[:,i]]
            assert abs(u[i]-s[i-L+1:i+1][::-1]@h/np.linalg.norm(h))<1e-12
d=pd.read_csv('mobility_counts.csv.gz')
for name,f,x,y,w2,h in mobility.draws(0):
    i=(d.profile==name)&(d.Hz==f)&(d.block==0)
    z=np.cos(np.angle(y[205:-5])-np.angle(y[204:-6]))
    assert (d.loc[i,'diff_d']==np.count_nonzero(np.sign(np.sign(z)+w2[205:-5])!=x[205:-5])).all()
    if name=='EPA':
        p=mobility.pulse([0,1000,5000])
        np.testing.assert_allclose(p,np.eye(30)[[12,13,17]],atol=1e-12)
v=pd.read_csv('correlation.csv').groupby('Hz').mean().drop(columns='block')
assert np.max(abs(v.values-j0(2*np.pi*v.index.values[:,None]*np.array([0,500,2000,10000])[None,:]/1e6)))<.019
print('FIR, fractional-delay integer limits, differential counts and covariance checks passed.')

"""Diagnostic nonlinear model-based DFE; no fitting, no pilot. Run after robustness.py.
Knows nominal Rapp saturation and ISI order, uses fixed nominal feedback taps.
Uses midpoint of predicted compressed levels for conditional ML hard decision.
"""
import RelayNet_DFE_Robustness as r
import numpy as np, pandas as pd, math
from numba import njit
from pathlib import Path
O=Path(__file__).resolve().parent
@njit
def decide(z,b,A):
 h0=1/np.sqrt(1+np.dot(b,b));out=np.ones(len(z))
 for k in range(len(z)):
  v=0.
  for j in range(min(k,len(b))):v+=h0*b[j]*out[k-j-1]
  lo=v-h0;hi=v+h0
  if not math.isinf(A):lo=lo/np.sqrt(1+(lo/A)**2);hi=hi/np.sqrt(1+(hi/A)**2)
  out[k]=1. if z[k] >= .5*(lo+hi) else -1.
 out[1:]=out[1:]*out[:-1].copy();return out
if __name__=='__main__':
 rows=[]
 for axis,v,c,snr in r.configs():
  A,L,u=c
  for block in range(r.B):
   rng=np.random.default_rng(900000+block);x,y,p=r.data(rng,r.N,snr,c);noise=rng.normal(0,np.sqrt(.5*10**(-snr/10)),r.N);fade=np.sqrt(rng.exponential(1.,r.N));sl=slice(30,-5);ph=.5*np.angle(np.sum(y[:20]**2));z=(y*np.exp(-1j*ph)).real
   for method,b in [('Nonlinear DFE midpoint',r.MEAN[:L-1]),('Nonlinear DFE damped',r.LOW[:L-1])]:
    out=np.where(decide(z,b,A)+noise/fade>=0,1.,-1.);rows.append(dict(block=block,method=method,seed=0,errors=int(np.count_nonzero(out[sl]!=x[sl])),bits=len(x[sl]),hop1_power=p,axis=axis,value=v,snr=snr,saturation=A,taps=L,uncertainty=u))
 raw=pd.read_csv(O/'RelayNet_Robustness_raw.csv');raw=raw[~raw.method.str.startswith('Nonlinear DFE')];allrows=pd.concat([raw,pd.DataFrame(rows)],ignore_index=True);allrows.to_csv(O/'RelayNet_Robustness_raw.csv',index=False);r.summarize(allrows.to_dict('records'))
 from scipy.stats import t
 allrows['ber']=allrows.errors/allrows.bits; pairs=[]
 for (axis,v),g in allrows.groupby(['axis','value']):
  a=g.groupby(['method','block']).ber.mean().unstack(0)
  for model in ['MLP frozen hard','MLP matched hard']:
   if model not in a:continue
   for method in ['Nonlinear DFE midpoint','Nonlinear DFE damped']:
    d=a[model]-a[method];ci=t.ppf(.975,r.B-1)*d.std(ddof=1)/np.sqrt(r.B);pairs.append(dict(axis=axis,value=v,comparison=model+' minus '+method,delta=d.mean(),ci95=ci,lower=d.mean()-ci,upper=d.mean()+ci))
 p=pd.read_csv(O/'RelayNet_Robustness_paired.csv');pd.concat([p,pd.DataFrame(pairs)]).to_csv(O/'RelayNet_Robustness_paired.csv',index=False)
 print(allrows.groupby(['axis','value','method']).ber.mean().unstack().round(5).to_string())

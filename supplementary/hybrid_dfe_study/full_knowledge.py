"""Full knowledge controls on identical hybrid-study test draws."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.signal import lfilter
from scipy.stats import t
from numba import njit
from pathlib import Path
import RelayNet_DFE_Robustness as r
O=Path(__file__).parent/'results';N=20000;B=100

def data(rng,n,snr,cfg):
 A,L,u=cfg;x=rng.choice([-1.,1.],n);s=np.cumprod(x);h=np.r_[1.,np.maximum(0,r.MEAN[:L-1]+u*r.HALF[:L-1]*rng.uniform(-1,1,L-1))];h/=np.linalg.norm(h);v=lfilter(h,[1.],s);a=v/np.sqrt(1+(v/A)**2);ph=rng.uniform(0,2*np.pi);sig=np.sqrt(.5*10**(-snr/10));y=a*np.exp(1j*ph)+sig*(rng.normal(size=n)+1j*rng.normal(size=n));return x,y,np.mean(a*a),h,ph
@njit(cache=True)
def dfe(z,h,A):
 s=np.ones(len(z));x=s.copy()
 for k in range(len(z)):
  v=0.
  for j in range(1,min(len(h),k+1)):v+=h[j]*s[k-j]
  lo=v-h[0];hi=v+h[0]
  if np.isfinite(A):lo/=np.sqrt(1+(lo/A)**2);hi/=np.sqrt(1+(hi/A)**2)
  s[k]=1. if z[k]>=(lo+hi)/2 else -1.;x[k]=s[k]*(s[k-1] if k else 1.)
 return x
@njit(cache=True)
def sequence(z,h,A,var):
 L=len(h);S=1<<(L-1);n=len(z);means=np.empty((L,S,2));nxt=np.empty((S,2),np.int64);bits=np.empty((S,2))
 for p in range(S):
  for b in range(2):
   nxt[p,b]=((p<<1)|b)&(S-1);bits[p,b]=(2*b-1)*(2*(p&1)-1)
   for k in range(L):
    v=h[0]*(2*b-1)
    for j in range(1,min(k+1,L)):v+=h[j]*(2*((p>>(j-1))&1)-1)
    means[k,p,b]=v/np.sqrt(1+(v/A)**2)
 cost=np.full(S,np.inf);cost[S-1]=0.;alpha=np.zeros((n+1,S));alpha[0,S-1]=1.;prev=np.empty((n,S),np.int16);metrics=np.empty((n,S,2))
 for k in range(n):
  nc=np.full(S,np.inf);kk=min(k,L-1);minm=np.inf
  for p in range(S):
   for b in range(2):
    q=nxt[p,b];e=(z[k]-means[kk,p,b])**2;metrics[k,p,b]=e;minm=min(minm,e);c=cost[p]+e
    if c<nc[q]:nc[q]=c;prev[k,q]=p
  cost=nc-np.min(nc)
  for p in range(S):
   for b in range(2):
    q=nxt[p,b];w=np.exp(-(metrics[k,p,b]-minm)/(2*var));metrics[k,p,b]=w;alpha[k+1,q]+=alpha[k,p]*w
  alpha[k+1]/=np.sum(alpha[k+1])
 ml=np.empty(n);state=np.argmin(cost)
 for k in range(n-1,-1,-1):
  p=prev[k,state];ml[k]=bits[p,state&1];state=p
 beta=np.ones(S);mp=np.empty(n)
 for k in range(n-1,-1,-1):
  nb=np.zeros(S);plus=0.;minus=0.
  for p in range(S):
   for b in range(2):
    q=nxt[p,b];w=metrics[k,p,b]*beta[q];nb[p]+=w;v=alpha[k,p]*w
    if bits[p,b]>0:plus+=v
    else:minus+=v
  mp[k]=1. if plus>=minus else -1.;beta=nb/np.sum(nb)
 return ml,mp

def main():
 prior=pd.read_csv(O/'raw.csv',dtype={'value':str});rows=[]
 for (axis,value),g in prior.groupby(['axis','value'],sort=False):
  snr=float(g.snr.iloc[0]);cfg=(float(value),3,1.) if axis=='Saturation' else (1.2,5,1.) if axis=='Unseen memory' else (1.2,3,float(value)) if axis=='Uncertainty' else (1.2,3,1.);A,L,_=cfg
  for block in range(B):
   rng=np.random.default_rng(4100000+block);x,y,power,h,ph=data(rng,N,snr,cfg);rng2=np.random.default_rng(4100000+block);xx,yy,pp=r.data(rng2,N,snr,cfg)
   assert np.array_equal(x,xx) and np.array_equal(y,yy) and power==pp and rng.bit_generator.state==rng2.bit_generator.state
   noise=rng.normal(0,np.sqrt(.5*10**(-snr/10)),N)/np.sqrt(rng.exponential(1.,N));sl=slice(205,-5);z=(y*np.exp(-1j*ph)).real;zb=(y*np.exp(-.5j*np.angle(np.sum(y[:20]**2)))).real;ml,mp=sequence(z,h,A,.5*10**(-snr/10))
   for name,u in [('Oracle linear DFE',dfe(z,h,np.inf)),('Oracle nonlinear DFE blind phase',dfe(zb,h,A)),('Oracle nonlinear DFE',dfe(z,h,A)),('Oracle MLSE',ml),('Oracle bit-MAP BCJR',mp)]:
    dst=np.where(u+noise>=0,1.,-1.);rows.append(dict(axis=axis,value=value,snr=snr,block=block,test_seed=4100000+block,method=name,seed=0,prefix=20 if name.endswith('blind phase') else 0,errors=int(np.sum(dst[sl]!=x[sl])),bits=len(x[sl]),hop1_power=power,relay_errors=int(np.sum(u[sl]!=x[sl]))))
  print('complete',axis,value,flush=True)
 df=pd.DataFrame(rows);df.to_csv(O/'oracle_raw.csv',index=False);prior['ber']=prior.errors/prior.bits;df['ber']=df.errors/df.bits;df['relay_ber']=df.relay_errors/df.bits;all_df=pd.concat([prior,df],ignore_index=True);agg=[];pairs=[]
 for (ax,v),g in all_df.groupby(['axis','value'],sort=False):
  block=g.groupby(['method','prefix','block']).ber.mean();ref=block.loc['Hybrid MLP DFE',200]
  for (method,p),gg in g.groupby(['method','prefix']):
   q=block.loc[method,p];ci=t.ppf(.975,B-1)*q.std(ddof=1)/np.sqrt(B);d=q-ref;di=t.ppf(.975,B-1)*d.std(ddof=1)/np.sqrt(B)
   agg.append(dict(axis=ax,value=v,method=method,prefix=p,ber=q.mean(),ci95=ci,relay_ber=gg.relay_ber.mean(),blocks=B,bits_per_seed=B*(N-210)));pairs.append(dict(axis=ax,value=v,method=method,prefix=p,reference='Hybrid MLP DFE 200',delta=d.mean(),lower=d.mean()-di,upper=d.mean()+di))
 pd.DataFrame(agg).to_csv(O/'oracle_comparison_summary.csv',index=False);pd.DataFrame(pairs).to_csv(O/'oracle_paired.csv',index=False)
if __name__=='__main__':main()

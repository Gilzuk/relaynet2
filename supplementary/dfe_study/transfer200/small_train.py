"""Run from this directory with Python 3 and NumPy, SciPy, pandas and g++."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
from scipy.signal import lfilter
from multiprocessing import Pool
from pathlib import Path
import sys

def channel(g,n,snr,case='reference'):
    x=g.choice([-1.,1.],n)
    s=np.cumprod(x)
    h=np.array([1.,g.uniform(.3,.7),g.uniform(.2,.5)])
    h/=np.linalg.norm(h)
    if case=='signed': h[1]*=-1
    if case=='complex': h=h*np.exp(1j*np.array([0,np.pi/3,-np.pi/4]))
    u=lfilter(h,[1.],s)
    A={'A07':.7,'A045':.45}.get(case,1.2)
    a=np.clip(u,-A,A) if case=='clip' else u/np.sqrt(1+(abs(u)/A)**2)
    ph=g.uniform(0,2*np.pi)
    if case=='drift': ph+=np.linspace(0,np.pi/2,n)
    y=a*np.exp(1j*ph)+np.sqrt(.5*10**(-snr/10))*(g.normal(size=n)+1j*g.normal(size=n))
    return x,s,y,ph

def features(y,ph):
    z=(y*np.exp(-1j*ph)).real
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(np.pad(z,5),11))

def train(job):
    seed,H,D=job
    g=np.random.default_rng(seed)
    X=[]; Y=[]
    for snr,total in zip([5,10,15],[53334,53333,53333]):
        for j in range(4):
            x,s,y,ph=channel(g,total//4+int(j<total%4),snr)
            X.append(np.c_[features(y,ph),np.r_[1.,s[:-1]],np.r_[1.,1.,s[:-2]]])
            Y.append(s)
    X=np.concatenate(X); Y=np.concatenate(Y)
    ls=np.linalg.lstsq(X,Y,rcond=None)[0]
    X=X[:,:D].astype('f'); Y=Y.astype('f')[:,None]
    g=np.random.default_rng(seed+3000)
    w=np.concatenate([g.uniform(-1/np.sqrt(f),1/np.sqrt(f),f*h) for f,h in [(D,H),(H,1)]]).astype('f')
    U=w[:D*H].reshape(D,H); V=w[D*H:].reshape(H,1)
    m=np.zeros_like(w); v=m.copy(); step=0
    for epoch in range(30):
        order=g.permutation(len(Y))
        for i in range(0,len(order),1024):
            ix=order[i:i+1024]; a=X[ix]; b=Y[ix]
            h=np.tanh(a@U); p=np.tanh(h@V)
            d=2/len(ix)*(p-b)*(1-p*p)
            grad=np.concatenate([(a.T@((d@V.T)*(1-h*h))).ravel(),(h.T@d).ravel()])
            step+=1
            m=.9*m+.1*grad; v=.999*v+.001*grad**2
            w-=.003*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    assert np.isfinite(w).all() and step==4710
    return ls,w

sizes=[(1,13),(2,13),(4,13),(8,13),(4,11)]
if __name__=='__main__':
 import time
 start=time.time()
 f=np.load('fits.npz')
 with Pool(8) as pool:
  for H,D in sizes:
   ls,w=zip(*pool.map(train,[(i,H,D) for i in range(4101,4301)],chunksize=1))
   np.testing.assert_allclose(ls,f['ls'],atol=1e-7)
   np.savez_compressed(f'small_{D}_{H}.npz',weights=w,seeds=np.arange(4101,4301))
   print(D,H,time.time()-start,flush=True)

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

def train(seed):
    g=np.random.default_rng(seed)
    X=[]; Y=[]
    for snr,total in zip([5,10,15],[53334,53333,53333]):
        for j in range(4):
            x,s,y,ph=channel(g,total//4+int(j<total%4),snr)
            X.append(np.c_[features(y,ph),np.r_[1.,s[:-1]],np.r_[1.,1.,s[:-2]]])
            Y.append(s)
    X=np.concatenate(X); Y=np.concatenate(Y)
    ls=np.linalg.lstsq(X,Y,rcond=None)[0]
    X=X.astype('f'); Y=Y.astype('f')[:,None]
    g=np.random.default_rng(seed+3000)
    w=np.concatenate([g.uniform(-1/np.sqrt(f),1/np.sqrt(f),f*h) for f,h in [(13,12),(12,1)]]).astype('f')
    U=w[:156].reshape(13,12); V=w[156:].reshape(12,1)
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
    np.savez(f'models/{seed}.npz',ls=ls,U=U,V=V)
    print('trained',seed,step,flush=True)

if __name__=='__main__' and sys.argv[1]=='train':
    Path('models').mkdir(exist_ok=True)
    with Pool(8) as pool: pool.map(train,range(4121,4301),chunksize=1)

cases=['reference','A07','A045','signed','complex','drift','clip']
def setup():
    import ctypes as ct
    global score,weights
    score=ct.CDLL('./score.so').score
    score.restype=None
    score.argtypes=[ct.c_int]+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*4
    weights=[]
    for seed in range(4101,4301):
        with np.load(f'models/{seed}.npz') as f:
            weights.append(np.concatenate([f[k].ravel() for k in ['ls','U','V']]))
SNR=int(os.environ.get("TEST_SNR","10"))
def run_block(b):
    rows=[]
    n=20000; sl=slice(205,-5)
    for case in cases:
        g=np.random.default_rng(25100000+b)
        x,s,y,_=channel(g,n,SNR,case)
        noise=g.normal(0,np.sqrt(.5*10**(-SNR/10)),n)/np.sqrt(g.exponential(1.,n))
        X=features(y,.5*np.angle(np.sum(y[:20]**2)))
        for i,w in enumerate(weights):
            ls=np.ones(n); net=np.ones(n)
            score(n,X,w,ls,net)
            if b==0 and i==0:
                for j in range(5,505):
                    a=np.r_[X[j],ls[j-1],ls[j-2]]
                    assert ls[j]==np.sign(a@w[:13])
                    a[-2:]=[net[j-1],net[j-2]]
                    assert net[j]==np.sign(np.tanh(a@w[13:169].reshape(13,12))@w[169:])
            row=[case,b,4101+i]
            for u in [ls,net]:
                bits=u[sl]*u[204:-6]
                row.extend([np.count_nonzero(bits!=x[sl]),np.count_nonzero(np.sign(bits+noise[sl])!=x[sl])])
            rows.append(row)
    return rows
if __name__=='__main__' and sys.argv[1]=='test':
    import csv,subprocess
    subprocess.run(['g++','-O3','-march=native','-ffast-math','-fPIC','-shared','score.cpp','-o','score.so'],check=True)
    with open(f'counts_{SNR}.csv','w') as f, Pool(8,initializer=setup) as pool:
        out=csv.writer(f)
        out.writerow(['case','block','seed','ls_relay','ls_dest','pc_relay','pc_dest'])
        for i,rows in enumerate(pool.imap(run_block,range(200))):
            out.writerows(rows)
            if i%10==0: print('block',i,flush=True)

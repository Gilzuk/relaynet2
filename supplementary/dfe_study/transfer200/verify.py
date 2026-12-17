"""Independent full-block reference scoring on a subset of draws and checks of training and aggregate BER."""
from study import channel, cases
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from archive import read
fits=np.load('fits.npz')
assert len(np.unique(fits['U'].reshape(200,-1),axis=0))==200
for snr in (0,5,10,20):
 cube=read(snr)

 for case in cases:
     seed=4211+cases.index(case)
     b=3+cases.index(case)
     g=np.random.default_rng(25100000+b)
     x,s,y,_=channel(g,20000,snr,case)
     n2=g.normal(0,np.sqrt(.5*10**(-snr/10)),len(x))
     h2=np.sqrt(g.exponential(1.,len(x)))
     z=np.real(y*np.exp(-.5j*np.angle(y[:20]@y[:20])))
     model={k:fits[k][seed-4101] for k in ('U','V','ls')}
     U,V,ls=[model[k].astype(float) for k in ['U','V','ls']]
     # Evaluate all four possible histories before following each receiver's own path.
     c=np.lib.stride_tricks.sliding_window_view(z,11)
     q=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
     nn=np.tanh((c@U[:11])[:,None,:]+(q@U[11:])[None,:,:])@V[:,0]
     linear=(c@ls[:11])[:,None]+q@ls[11:]
     result=[]
     for scores in [linear,nn]:
         state=3; decisions=[]
         for row in scores:
             current=int(row[state]>=0)
             decisions.append(1 if current==state//2 else -1)
             state=current*2+state//2
         bits=np.array(decisions)[200:]
         sl=slice(205,-5)
         result.extend([sum(bits!=x[sl]),sum(np.sign(h2[sl]*bits+n2[sl])!=x[sl])])
     assert (cube[cases.index(case),seed-4101,b]==result).all(),case
 p=(1-np.sqrt(1/(1+10**(-snr/10))))/2
 for row in cube.mean(axis=(1,2))/19790:
    for r,d in row.reshape(2,2):
        assert abs(d-(p+(1-2*p)*r))<.0005
 print(snr,'dB: all 28 independent counts and 14 end-to-end checks passed.')

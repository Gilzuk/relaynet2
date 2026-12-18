import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from factory import pair,np
import multiprocessing as mp,ctypes as ct,pandas as pd
lib=ct.CDLL('./control.so')
I=ct.c_int;D=ct.c_double;V=ct.c_void_p
lib.detect.argtypes=[I,I,V,V,I,V,V,D,V,V];lib.detect.restype=I
lib.propagate.argtypes=[I,I,V,V,V,V,D];lib.propagate.restype=None
n=20000;P=4096
def link(x,H,noise,A):
 h=np.ascontiguousarray(H);K=h.shape[1];u=np.pad(x,(K-13,12));y=np.empty(n,complex)
 lib.propagate(n,K,u.ctypes.data,h.ctypes.data,noise.ctypes.data,y.ctypes.data,A)
 return y
import sys,json
from pathlib import Path
def rx(y,p,m,rate,net=None):
 d=np.empty(n);stats=np.zeros(2);log=np.empty(((n-P+39)//40,4)) if m==3 else None
 skip=lib.detect(n,P,y.ctypes.data,p.ctypes.data,m,d.ctypes.data,stats.ctypes.data,rate,net.ctypes.data if net is not None else None,log.ctypes.data if m==3 else None)
 return d,stats[0]/(n-P),skip,stats[1]
net=np.load('weights.npz')['NN']
modes={'Fixed':0,'Margin':1,'VSS':2,'NN1':5,'Event':6}
def one(b):
 g=np.random.default_rng([917521,b]);x=g.choice([-1.,1.],n);pil=x[:P].copy()
 n1,n2=[(g.normal(size=n)+1j*g.normal(size=n))/np.sqrt(2) for _ in range(2)]
 out=[]
 for hz,A in ([(20,.65)] if b<44000 else [(5,1.2),(20,1.2),(70,1.2)]):
  H,G,*_=pair(b,120,60,hz);scale=10**(-14/20)
  y=link(x,H,n1*scale,A)
  for name,m in modes.items():
   d,mu,skip,calls=rx(y,pil,m,.05,net)
   d[:P]=pil
   dest=rx(link(d,G,n2*scale,1.2),pil,0,.05)[0]
   out.append([b,hz,A,name,mu,skip,calls,np.count_nonzero(d[P:]!=x[P:]),np.count_nonzero(dest[P:]!=x[P:])])
 return out
if __name__=='__main__':
 with mp.get_context('fork').Pool(6) as pool:
  rows=[]
  for i,v in enumerate(pool.imap(one,range(43000,44000),chunksize=4)):
   rows+=v
   if i%200==199:print(i+1,flush=True)
   if i+1 in (1000,2000,2400):
    pd.DataFrame(rows,columns='trial hz A method mean_step skipped calls relay dest'.split()).to_csv('periodic.csv',index=False)

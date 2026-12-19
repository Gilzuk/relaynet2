import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from factory import pair,np
import multiprocessing as mp,ctypes as ct,pandas as pd
lib=ct.CDLL('./residual.so')
I=ct.c_int;D=ct.c_double;V=ct.c_void_p
lib.detect.argtypes=[I,I,V,V,I,V,V];lib.detect.restype=I
lib.propagate.argtypes=[I,I,V,V,V,V,D];lib.propagate.restype=None
n=20000;P=4096
def link(x,H,noise,A):
 h=np.ascontiguousarray(H);K=h.shape[1];u=np.pad(x,(K-13,12));y=np.empty(n,complex)
 lib.propagate(n,K,u.ctypes.data,h.ctypes.data,noise.ctypes.data,y.ctypes.data,A)
 return y
def rx(y,p,m):
 d=np.empty(n);s=np.zeros(32,np.int32)
 c=lib.detect(n,P,y.ctypes.data,p.ctypes.data,m,d.ctypes.data,s.ctypes.data)
 lock=np.flatnonzero(np.convolve((s<=1).astype(int),[1,1,1],'valid')==3)
 return d,c,(lock[0]+3)*128 if len(lock) else np.nan
def one(b):
 g=np.random.default_rng([917521,b]);x=g.choice([-1.,1.],n);pil=x[:P].copy()
 n1,n2=[(g.normal(size=n)+1j*g.normal(size=n))/np.sqrt(2) for _ in range(2)]
 out=[]
 for L,B,hz,A,snr in cells:
  H,G,*_=pair(b,L,B,hz);scale=10**(-snr/20)
  y=link(x,H,n1*scale,A)
  for m,name in enumerate(['DFE','Linear','NN4','Cubic']):
   d,c,lock=rx(y,pil,m);d[:P]=pil
   dest=rx(link(d,G,n2*scale,1.2),pil,0)[0]
   out.append([b,L,hz,A,snr,name,c,lock,sum_np(x[P:]!=d[P:]),sum_np(x[P:]!=dest[P:])])
 return out
sum_np=np.count_nonzero
cells=[(120,60,hz,1.2,s) for hz in (5,20,70) for s in (10,14,18)]+[(120,60,20,a,14) for a in (0,.65)]+[(300,150,hz,1.2,14) for hz in (5,20,70)]
if __name__=='__main__':
 with mp.Pool(6) as pool:
  rows=[]
  for j,batch in enumerate(pool.imap(one,range(20000,20200),chunksize=2)):
   rows+=batch
   if j%20==19:print(j+1,flush=True)
 pd.DataFrame(rows,columns='trial length hz A snr method active lock relay dest'.split()).to_csv('trials.csv',index=False)

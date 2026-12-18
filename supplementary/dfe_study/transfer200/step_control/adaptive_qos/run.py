import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from factory import pair,np
import multiprocessing as mp,ctypes as ct,pandas as pd
lib=ct.CDLL('./qos.so')
I=ct.c_int;D=ct.c_double;V=ct.c_void_p
lib.detect.argtypes=[I,I,V,V,I,I,V,V,V];lib.detect.restype=None
lib.propagate.argtypes=[I,I,V,V,V,V,D];lib.propagate.restype=None
n=20000;P=4096
def link(x,H,noise,A):
 h=np.ascontiguousarray(H);K=h.shape[1];u=np.pad(x,(K-13,12));y=np.empty(n,complex)
 lib.propagate(n,K,u.ctypes.data,h.ctypes.data,noise.ctypes.data,y.ctypes.data,A)
 return y
import sys,json
from pathlib import Path
net=np.load('weights.npz')['NN']
def rx(y,p,m,j):
 d=np.empty(n);s=np.zeros(4,np.int32)
 lib.detect(n,P,y.ctypes.data,p.ctypes.data,m,j,net.ctypes.data,d.ctypes.data,s.ctypes.data)
 return d,s
settings=[('Strong',20,.65,14),('Slow',5,1.2,14),('Medium',20,1.2,14),('Fast',70,1.2,14),('LowSNR',20,1.2,10),('HighSNR',20,1.2,18),('Jump',20,1.2,14)]
names=[('Fixed',0,0),('Event',1,0)]+[(m+'-'+s,k,j) for k,m in [(2,'Skip'),(3,'Margin'),(4,'NN')] for j,s in enumerate(['Safe','Balanced','Eco'])]
def one(b):
 g=np.random.default_rng([917521,b]);x=g.choice([-1.,1.],n);pil=x[:P].copy()
 n1,n2=[(g.normal(size=n)+1j*g.normal(size=n))/np.sqrt(2) for _ in range(2)]
 out=[]
 for tag,hz,A,snr in settings:
  if b>=50400 and tag!='Strong':continue
  H,G,*_=pair(b,120,60,hz);scale=10**(-snr/20)
  if tag=='Jump':H[240:]*=np.exp(1j*np.pi/4)
  y=link(x,H,n1*scale,A)
  for name,m,j in names:
   d,s=rx(y,pil,m,j);d[:P]=pil
   dest=rx(link(d,G,n2*scale,1.2),pil,0,0)[0]
   out.append([b,tag,hz,A,snr,name,*s,np.count_nonzero(d[P:]!=x[P:]),np.count_nonzero(dest[P:]!=x[P:]),np.count_nonzero(d[12000:12512]!=x[12000:12512])])
 return out
if __name__=='__main__':
 with mp.get_context('fork').Pool(6) as pool:
  rows=[]
  for i,v in enumerate(pool.imap(one,range(50000,51000),chunksize=4)):
   rows+=v
   if i%100==99:print(i+1,flush=True)
 pd.DataFrame(rows,columns='trial tag hz A snr method skipped gates alert zero relay dest post'.split()).to_csv('trials.csv',index=False)

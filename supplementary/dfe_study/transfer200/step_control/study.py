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
 d=np.empty(n);stats=np.zeros(1);log=np.empty(((n-P+39)//40,4)) if m==3 else None
 skip=lib.detect(n,P,y.ctypes.data,p.ctypes.data,m,d.ctypes.data,stats.ctypes.data,rate,net.ctypes.data if net is not None else None,log.ctypes.data if m==3 else None)
 return d,stats[0]/(n-P),skip,log
dev=[(120,hz,1.2,s) for hz in (5,20,70) for s in (10,14,18)]
test=dev+[(300,hz,1.2,14) for hz in (5,20,70)]+[(120,20,a,14) for a in (0,.65)]
rates=[.01,.025,.05,.1,.2,.4]
modes={'Fixed':0,'Margin':1,'VSS':2,'Affine':4,'NN':5}
def one(b):
 g=np.random.default_rng([917521,b]);x=g.choice([-1.,1.],n);pil=x[:P].copy()
 n1,n2=[(g.normal(size=n)+1j*g.normal(size=n))/np.sqrt(2) for _ in range(2)]
 out=[]
 for L,hz,A,snr in (test if stage=='test' else dev):
  H,G,*_=pair(b,L,L//2,hz);scale=10**(-snr/20)
  y=link(x,H,n1*scale,A)
  if stage=='train':
   d,_,_,a=rx(y,pil,3,[.025,.05,.1,.2][b%4])
   out.append(np.column_stack([a,d[P::40]*x[P::40]]))
   continue
  for name,m in modes.items():
   for rate in (rates if stage=='valid' else [best[name]]):
    d,mu,skip,_=rx(y,pil,m,rate,nets.get(name))
    d[:P]=pil
    err=np.count_nonzero(x[P:]!=d[P:])
    if stage=='valid':out.append([name,rate,err]);continue
    dest=rx(link(d,G,n2*scale,1.2),pil,0,.05)[0]
    out.append([b,L,hz,A,snr,name,rate,mu,skip,err,np.count_nonzero(dest[P:]!=x[P:])])
 return out
def fit(a):
 from sklearn.neural_network import MLPRegressor
 x=a[:,:4];y=a[:,4];mu=x.mean(0);sd=x.std(0);z=(x-mu)/sd
 m=MLPRegressor(hidden_layer_sizes=(4,),activation='relu',solver='adam',max_iter=60,batch_size=512,random_state=17,tol=1e-6).fit(z,y)
 w=m.coefs_[0]/sd[:,None];bias=m.intercepts_[0]-mu@w
 v=np.r_[w.T.ravel(),bias,m.coefs_[1].ravel(),m.intercepts_[1]]
 assert np.allclose(m.predict(z),np.maximum(x@w+bias,0)@v[20:24]+v[24])
 lin=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=None)[0]
 np.savez('weights.npz',NN=v,Affine=lin)
if __name__=='__main__':
 stage=sys.argv[1]
 if stage!='train':nets=dict(np.load('weights.npz'))
 if stage=='test':best=json.load(open('rates.json'))
 ids={'train':range(30000,30080),'valid':range(31000,31060),'test':range(32000,32400)}[stage]
 with mp.get_context('fork').Pool(6) as pool:
  a=[]
  for i,v in enumerate(pool.imap(one,ids,chunksize=2)):
   a.extend(v)
   if i%20==19:print(stage,i+1,flush=True)
 if stage=='train':fit(np.concatenate(a))
 if stage=='valid':
  table=pd.DataFrame(a,columns=['name','rate','errors']).groupby(['name','rate']).errors.sum().unstack()
  table.to_csv('validation.csv');print(table);json.dump(table.idxmin(axis=1).to_dict(),open('rates.json','w'))
 if stage=='test':pd.DataFrame(a,columns='trial length hz A snr method rate mean_step skipped relay dest'.split()).to_csv('trials.csv',index=False)

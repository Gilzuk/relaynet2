from teacher import *
import itertools
lib=ct.CDLL('./libcoded.so')
fn2=lib.teach2;fn2.argtypes=teach.argtypes;fn2.restype=None
fec=lib.fec;fec.argtypes=[I,D,D];fec.restype=None
K=4;P=4096;frames=38
perm=np.random.default_rng(44772).permutation(404)
inv=np.argsort(perm)
def masks():
 a=[g<<i for i in range(2*K+1) for g in [7,5]]
 for n in range(2,7):
  for ids in itertools.combinations(range(len(a)),n):
   v=0
   for j in ids:v^=a[j]
   if v==1<<(K+2):yield ids
checks=list(masks())
def enc(x):
 a=np.pad(x,((0,0),(2,2)),constant_values=1.)
 v=a[:,2:]*a[:,:-2]
 return np.stack([v*a[:,1:-1],v],axis=-1).reshape(len(x),404)
def votes(z):
 # Missing future parity features are assigned zero. Earlier encoder inputs were +1.
 a=np.pad(np.tanh(3*z),((0,0),(2*K,2*K)),constant_values=(1.,0.))
 q=np.ones((len(checks),len(z),200))
 for j,c in enumerate(checks):
  for k in c:q[j]*=a[:,k:k+400:2]
 return q.reshape(len(checks),-1).T
def viterbi(z):
 out=np.empty((len(z),200));fec(len(z),np.ascontiguousarray(z,float),out);return out
def fit():
 g=np.random.default_rng(780239)
 x=g.choice([-1.,1.],(800,200));c=enc(x)
 np.testing.assert_array_equal(viterbi(c),x)
 z=c+g.uniform(.25,1.1,(len(x),1))*g.normal(size=c.shape)
 X=votes(z);y=x.ravel()
 w=np.ones(len(checks))
 for j in range(100):
  m=(X@w)*y
  w-=.8*(X.T@(-y/(1+np.exp(m)))/len(y)+.0001*w)
 np.testing.assert_array_equal(np.sign(votes(c)@w),x.ravel())
 print('checks',len(checks),'clean decode verified',flush=True)
 return w
def source(x,pil,fill):
 return np.cumprod(np.r_[pil,enc(x)[:,perm].ravel(),fill])
def eq(y,p,neural):
 d=np.empty(len(y));q=np.empty(len(y))
 fn2(len(y),int(neural) if neural else -1,y,p,p,d,q)
 q[P-1]=p[P-1]
 z=q[P:P+404*frames]*q[P-1:P-1+404*frames]
 return z.reshape(frames,-1)[:,inv]
def decode_data(z,which):
 if which=='NN':return np.sign(votes(z)@w).reshape(-1,200)
 return viterbi(np.sign(z) if which=='hard' else z)
chains=['DFE+soft','NN2+soft','NN2+hard','NN2+NN']
def coded_trial(arg):
 case,b,n=arg
 x,H,N=inputs('ETU' if case=='ETU' else 'Echo64',10,300 if case=='fast' else 70,b)
 g=np.random.default_rng([77010,b])
 info=g.choice([-1.,1.],(frames,200))
 pil=x[:P];fill=x[P+404*frames:]
 t=source(info,pil,fill);p=np.r_[t[:P],np.zeros(len(t)-P)]
 y=forward(t,H[0],N[0]*10**(-n/20))
 if case=='jump':
  for lo,hi in [(7600,13700),(13700,20000)]:
   a=H[0].copy();delay=a.shape[1]-13-np.arange(a.shape[1])
   if lo==7600:a[:,delay>=10]*=-.8
   else:a[:,delay<22]*=.15;a[:,delay>=22]*=1j
   y[lo:hi]=forward(t,a,N[0]*10**(-n/20))[lo:hi]
 scores=[eq(y,p,False),eq(y,p,True)]
 row=[]
 for i,kind in enumerate(['soft','soft','hard','NN']):
  r=decode_data(scores[int(i>0)],kind)
  v=forward(source(r,pil,fill),H[1],N[1]*10**(-n/20))
  d=decode_data(eq(v,p,i>0),kind)
  row.append([(r!=info).sum(),(d!=info).sum(),np.any(d!=info,axis=1).sum()])
 return row
if __name__=='__main__':
 w=fit();start=time.time()
 with s.Pool(8) as pool:
  for c in ['slow','ETU','jump','fast']:
   z=np.array(pool.map(coded_trial,[(c,b,n) for n in [10,15,20] for b in range(200)],chunksize=2),dtype=np.uint16).reshape(3,200,4,3)
   np.savez_compressed(f'coded_{c}.npz',counts=z,chains=chains,snrs=[10,15,20],weights=w,bits=7600,frames=frames)
   print(c,time.time()-start,z[:,:,:,1].mean(1)/7600,flush=True)

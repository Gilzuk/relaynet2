import study as s
from partial_csi import np,generate,mid,parameters,project,amp
import ctypes as ct,time,sys
lib=ct.CDLL('./libstress.so')
D=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
C=np.ctypeslib.ndpointer(np.complex128,flags='C_CONTIGUOUS')
lib.feedback.argtypes=[ct.c_int,D,D,D];lib.sequence.argtypes=[ct.c_int,C,C,ct.c_int,D]
lib.feedback.restype=lib.sequence.restype=None
with np.load('fits.npz') as f:
 weights=np.c_[f['U'].reshape(200,-1),f['V'].reshape(200,-1)].astype(float)
B=2*((np.arange(8)[:,None]>>np.arange(2,-1,-1))&1)-1
def pa(u,case):
 if case=='clip':return np.clip(u,-1.2,1.2)
 A={'A045':.45,'A07':.7}.get(case,1.2)
 return u/np.sqrt(1+(abs(u)/A)**2)
def table(h,case='ref'):
 a=np.broadcast_to(h,(3,3)).copy() if h.ndim==1 else h.copy()
 a[0,1:]=0;a[1,2]=0
 return np.ascontiguousarray(pa(a@B.T,case),complex)
nom=table(mid)
pilot=np.tile([-1.,-1,-1,1,-1,1,1,1],5)[:34]
P=np.stack([pilot[2:],pilot[1:-1],pilot[:-2]],1)
R=np.all(P[:,None]==B,axis=2).T
assert np.all(R.sum(1)==4)
def prior(y):
 phase=np.angle(np.vdot(nom[2],y))
 return nom*np.exp(1j*phase)
def pilots(y):
 avg=R@y/4
 # Opposite input signs have opposite means for all tested amplifiers.
 raw=(avg-avg[::-1])/2
 start=prior(raw)
 u=start.copy();u[2]=raw
 return u,(u+start)/2
def detect(y,mu=None,w=None,track=False):
 d=np.empty(len(y))
 if w is not None:lib.feedback(len(y),np.r_[project(y),np.zeros(5)],w,d)
 else:lib.sequence(len(y),y,mu,2 if track else int(len(mu)>3),d)
 return d
def blind(y,h=mid):
 return table(h)*np.exp(.5j*np.angle(np.sum(y[:20]**2)))
cases=['ref','A07','A045','clip','signed','complex','slow','fast']
methods=['DFE','nominal','raw34','shrink34','initial','matched','track34','blindtrack']
def setup(case,b,j,h,ph,noise,snr):
 g=np.random.default_rng(87400000+2*b+j)
 if case in ('signed','complex'):
  taps=g.uniform(.15,.95,2)*(g.choice([-1.,1.],2) if case=='signed' else np.exp(1j*g.uniform(-np.pi,np.pi,2)))
  h=np.r_[1.,taps];h/=np.linalg.norm(h)
 if case in ('slow','fast'):
  # Relative path rotations over a payload. The pilots see the initial channel.
  v=np.linspace(0,2*np.pi*(.25 if case=='slow' else 2),len(noise))
  h=h*np.exp(1j*v[:,None]*np.array([0,1,-1]))
 h0=h if h.ndim==1 else h[0]
 rot=np.exp(1j*ph)
 p=rot*pa(P@h0,case)+np.sqrt(.5*10**(-snr/10))*(g.normal(size=32)+1j*g.normal(size=32))
 tables=[None,None,*pilots(p),rot*table(h0),rot*table(h,case)]
 tables.append(tables[2])
 def channel(t):
  u=np.convolve(t,h)[:len(t)] if h.ndim==1 else h[:,0]*t+np.r_[0,t[:-1]]*h[:,1]+np.r_[0,0,t[:-2]]*h[:,2]
  return np.ascontiguousarray(rot*pa(u,case)+noise)
 return channel,tables
def score(x,t,d):
 r=t[200:-5]*t[199:-6];q=d[200:-5]*d[199:-6]
 e=r!=x[205:-5];f=q!=r
 return [e.sum(),f.sum(),(e&f).sum(),(e^f).sum()]
def run(job):
 snr,b=job
 x,y,h,ph,c,pc,n2=generate(snr,b)
 a=np.cumprod(x);n1=y-np.exp(1j*ph)*amp(np.convolve(a,h)[:len(a)])
 results=[]
 for case in cases:
  chan,T=setup(case,b,0,h,ph,n1,snr)
  chan2,U=setup(case,b,1,c,pc,n2,snr)
  z=chan(a);row=[]
  if case=='ref':assert np.allclose(z,y)
  for i,name in enumerate(methods):
   w=weights[b] if i==0 else None
   t=detect(z,blind(z) if i in (1,7) else T[i],w,i>=6)[5:]
   v=chan2(t)
   d=detect(v,blind(v) if i in (1,7) else U[i],w,i>=6)
   row.append(score(x,t,d))
  results.append(row)
 reg=[]
 for m in (-20,-15,-10,-5):
  key=['blind'+str(m)]
  H=next(parameters(h,ph,snr,b,0,key))[0];G=next(parameters(c,pc,snr,b,1,key))[0]
  for alpha in (1,.5,.125,0):
   t=detect(y,blind(y,mid+alpha*(H-mid)))[5:]
   v=np.exp(1j*pc)*amp(np.convolve(t,c)[:len(t)])+n2
   reg.append(score(x,t,detect(v,blind(v,mid+alpha*(G-mid)))))
 return results,reg
if __name__=='__main__':
 start=time.time()
 with s.Pool(8) as pool:
  for snr in [10,5,0,20]:
   r,u=zip(*pool.map(run,[(snr,b) for b in range(200)],chunksize=2))
   r=np.array(r,dtype=np.uint16);u=np.array(u,dtype=np.uint16).reshape(200,4,4,4)
   f=np.load(f'csi_{snr}.npz');v=f['counts'];m=list(f['modes'])
   np.testing.assert_array_equal(r[:,0,0],np.load(f'cascade_{snr}.npz')['counts'][np.arange(200),np.arange(200),1,:4])
   for j,k in [(1,'nominal_5'),(5,'exact_5')]:np.testing.assert_array_equal(r[:,0,j],v[:,m.index(k)])
   for j,k in enumerate([-20,-15,-10,-5]):
    np.testing.assert_array_equal(u[:,j,0],v[:,m.index('blind'+str(k))])
    np.testing.assert_array_equal(u[:,j,-1],r[:,0,1])
   np.savez_compressed(f'stress_{snr}.npz',counts=r,reg=u,cases=cases,methods=methods,nmse=[-20,-15,-10,-5],alpha=[1,.5,.125,0],bits=19790)
   print(snr,time.time()-start,r[:,:,:,3].mean(0)/19790,u[:,:,:,3].mean(0)/19790,flush=True)

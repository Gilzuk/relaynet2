"""Nonlinear Viterbi at both nodes. Reuse cascade inputs with zero initial channel memory."""
import study as s
from cascade import np,ct,subprocess,observations
from itertools import product
import time
modes=['nominal_5','nominal_full','exact_blind','oracle']
mid=np.array([1.,.5,.35]);mid/=np.linalg.norm(mid)
def init():
 global fn
 fn=ct.CDLL('./trellis.so').estimate
 ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
 fn.argtypes=[ct.c_int,ptr,ptr,ct.c_int,ptr];fn.restype=None
def decode(z,h,lag=-1):
 a=np.empty_like(z);fn(len(z),np.ascontiguousarray(z),h,lag,a);return a
def amp(u):return u/np.sqrt(1+(u/1.2)**2)
def project(y,ph=None):
 if ph is None:ph=.5*np.angle(np.sum(y[:20]**2))
 return np.ascontiguousarray((y*np.exp(-1j*ph)).real)
def validate():
 rng=np.random.default_rng(22356)
 for n in (7,9,11):
  seq=np.array(list(product((-1.,1.),repeat=n)))
  for _ in range(12):
   h=np.r_[1.,rng.uniform(.3,.7),rng.uniform(.2,.5)];h/=np.linalg.norm(h)
   z=rng.normal(size=n)
   cost=(amp(s.lfilter(h,[1.],seq,axis=1))-z)**2
   full=seq[cost.sum(1).argmin()]
   early=np.array([seq[cost[:,:i+6].sum(1).argmin(),i] for i in range(n)])
   np.testing.assert_array_equal(decode(z,h),full)
   np.testing.assert_array_equal(decode(z,h,5),early)
 print("36 exhaustive checks per traceback rule passed",flush=True)
def run(job):
 snr,b=job
 g=np.random.default_rng(25100000+b)
 x,_,y,ph=s.channel(g,20000,snr)
 g=np.random.default_rng(25100000+b);g.choice([-1.,1.],20000)
 h=np.array([1.,g.uniform(.3,.7),g.uniform(.2,.5)]);h/=np.linalg.norm(h)
 assert g.uniform(0,2*np.pi)==ph
 g=np.random.default_rng(43100000+b)
 h2=np.array([1.,g.uniform(.3,.7),g.uniform(.2,.5)]);h2/=np.linalg.norm(h2)
 ph2=g.uniform(0,2*np.pi)
 nr,ni=np.sqrt(.5*10**(-snr/10))*g.normal(size=(2,19995))
 if b in (0,137,100000):
  o=observations(snr,b)
  for a,r in zip((x,project(y),np.r_[h2,np.cos(ph2),np.sin(ph2)],nr,ni),o): np.testing.assert_array_equal(a,r)
 result=[]
 for mode in modes:
  nominal=mode.startswith('nominal');oracle=mode=='oracle';lag=5 if mode=='nominal_5' else -1
  a=decode(project(y,ph if oracle else None),mid if nominal else h,lag)[5:]
  y2=amp(np.convolve(a,h2)[:len(a)])*np.exp(1j*ph2)+nr+1j*ni
  d=decode(project(y2,ph2 if oracle else None),mid if nominal else h2,lag)
  r=a[200:-5]*a[199:-6];q=d[200:-5]*d[199:-6]
  e=r!=x[205:-5];f=q!=r
  assert np.array_equal(e^f,q!=x[205:-5])
  result.append([np.count_nonzero(t) for t in (e,f,e&f,e^f)])
 return result
if __name__=='__main__':
 subprocess.run(['g++','-O3','-march=native','-shared','-fPIC','nonlinear_viterbi.cpp','-o','trellis.so'],check=True)
 init();validate();start=time.time()
 with s.Pool(9,initializer=init) as pool:
  for n,total in [(10,200),(0,200),(5,200),(20,200),(20,40000)]:
   offset=0 if total==200 else 100000
   a=np.array(pool.map(run,[(n,offset+b) for b in range(total)],chunksize=10),dtype=np.uint16)
   np.savez_compressed('viterbi_'+(str(n) if not offset else 'fresh')+'.npz',counts=a,snr=n,modes=modes,bits=19790,block_ids=np.arange(total)+offset,metrics=['hop1','hop2','joint','destination'])
   print(n,total,a.mean(0)[:,3]/19790,time.time()-start,flush=True)

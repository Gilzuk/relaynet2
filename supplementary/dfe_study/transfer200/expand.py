"""Additional shared reference blocks. Run after bounds_sweep.py."""
import study as s
from archive import read,np,metrics,Path
import ctypes as ct,subprocess,time
budget={12:1000,14:1000,16:1000,18:20000,20:20000}
def init():
 global fun,w
 fun=ct.CDLL('./packed.so').packed
 fun.argtypes=[ct.c_int]+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*4+[np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
 fun.restype=None
 with np.load('fits.npz') as f:
  w=np.ascontiguousarray(np.concatenate([f[k].reshape(200,-1) for k in ('ls','U','V')],axis=1).reshape(25,8,181).transpose(0,2,1),dtype=float)
def calc(job):
 snr,b=job
 g=np.random.default_rng(25100000+b)
 n=20000
 x,_,y,_=s.channel(g,n,snr)
 noise=g.normal(0,np.sqrt(.5*10**(-snr/10)),n)/np.sqrt(g.exponential(1.,n))
 z=np.ascontiguousarray((y*np.exp(-.5j*np.angle(np.sum(y[:20]**2)))).real)
 out=np.zeros((200,4),np.int32)
 fun(n,x,noise,z,w,out)
 assert out.max()<=19790 and out.min()>=0
 return out.astype('uint16')
def first(n):
 return read(n)[0] if n==20 else np.load(f'reference_{n}.npz')['counts']
if __name__=='__main__':
 subprocess.run(['g++','-O3','-march=native','-ffast-math','-fPIC','-shared','packed.cpp','-o','packed.so','-lmvec'],check=True)
 t=time.time()
 with s.Pool(9,initializer=init) as p:
  for n,total in budget.items():
   for start in range(0,total,200):
    path=Path(f'part_{n}_{start}.npy')
    if path.exists():continue
    a=np.stack(p.map(calc,[(n,b) for b in range(start,start+200)],chunksize=1),axis=1)
    if start==0:
     while n!=20 and not Path(f'reference_{n}.npz').exists():time.sleep(1)
     old=first(n)
     assert np.array_equal(a,old),(n,np.count_nonzero(a!=old))
    np.save(path,a)
    print(n,start+200,round(time.time()-t,1),flush=True)

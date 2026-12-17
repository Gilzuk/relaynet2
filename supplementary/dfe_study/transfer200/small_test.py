from small_train import *
import ctypes as ct,time,subprocess
from archive import read
def load(H,D):
 if H==12:
  f=np.load('fits.npz');w=np.c_[f['U'].reshape(200,-1),f['V'].reshape(200,-1)]
 else:w=np.load(f'small_{D}_{H}.npz')['weights']
 return np.ascontiguousarray(w.reshape(25,8,-1).transpose(0,2,1),float)
def trial(job):
 n,b,H,D=job
 g=np.random.default_rng(25100000+b)
 x,_,y,_=channel(g,20000,n)
 noise=g.normal(0,np.sqrt(.5*10**(-n/10)),len(x))/np.sqrt(g.exponential(1.,len(x)))
 z=np.ascontiguousarray((y*np.exp(-.5j*np.angle(np.sum(y[:20]**2)))).real)
 out=np.zeros((200,2),np.int32)
 fun(D,H,x,noise,z,weights,out)
 if b==0 and n==10:
  w=weights[0,:,0];U=w[:D*H].reshape(D,H);v=w[D*H:]
  t=np.ones(len(x))
  for i in range(5,19995):
   u=np.concatenate((z[i-5:i+6],t[i-2:i][::-1]))[:D]
   t[i]=np.sign(np.tanh(u@U)@v)
  q=t[205:-5]*t[204:-6];s=x[205:-5]
  np.testing.assert_array_equal(out[0],[(q!=s).sum(),(np.sign(q+noise[205:-5])!=s).sum()])
 return out.astype('uint16')
if __name__=='__main__':
 subprocess.run('g++ -O3 -march=native -ffast-math -shared -fPIC small.cpp -o small.so -lmvec'.split(),check=True)
 fun=ct.CDLL('./small.so').evaluate;fun.restype=None
 fun.argtypes=[ct.c_int]*2+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*4+[np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
 start=time.time()
 for H,D in [(12,13)]+sizes:
  if H!=12:
   while not Path(f'small_{D}_{H}.npz').exists():time.sleep(2)
  weights=load(H,D)
  with Pool(8) as pool:
   ns=[10] if H==12 else [10,0,5,1,2,3,4,6,7,8,9,12,14,16,18,20]
   data={}
   for n in ns:
    z=np.stack(pool.map(trial,[(n,b,H,D) for b in range(200)],chunksize=2),axis=1)
    if H==12:np.testing.assert_array_equal(z,read(10)[0][:,:,2:])
    data[str(n)]=z
    print(H,D,n,round(time.time()-start,1),z.mean((0,1))/19790,flush=True)
   if H!=12:np.savez_compressed(f'width_{D}_{H}.npz',**data)

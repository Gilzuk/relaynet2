"""Two independent composite links. Run from transfer200 on an AVX-512 host."""
import study as s
import numpy as np
import ctypes as ct
import subprocess,time
from archive import read
def init():
 global fun,w
 fun=ct.CDLL('./libcascade.so').cascade
 fun.restype=None
 fun.argtypes=[ct.c_int]+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*6+[np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
 with np.load('fits.npz') as f:
  w=np.ascontiguousarray(np.concatenate([f[k].reshape(200,-1) for k in ('ls','U','V')],axis=1).reshape(25,8,181).transpose(0,2,1),dtype=float)
def observations(snr,b):
 n=20000;m=n-5
 x,_,y,_=s.channel(np.random.default_rng(25100000+b),n,snr)
 z=np.ascontiguousarray((y*np.exp(-.5j*np.angle(np.sum(y[:20]**2)))).real)
 g=np.random.default_rng(43100000+b)
 h=np.array([1.,g.uniform(.3,.7),g.uniform(.2,.5)])
 h/=np.linalg.norm(h)
 ph=g.uniform(0,2*np.pi)
 noise=np.sqrt(.5*10**(-snr/10))*g.normal(size=(2,m))
 return x,z,np.r_[h,np.cos(ph),np.sin(ph)],*noise
def run(job):
 obs=observations(*job)
 out=np.zeros((200,2,5),np.int32)
 fun(20000,*obs,w,out)
 assert (out[:,:,3]==out[:,:,0]+out[:,:,1]-2*out[:,:,2]).all()
 return out.astype(np.uint16)
if __name__=='__main__':
 subprocess.run(['g++','-O3','-march=native','-ffast-math','-fPIC','-shared','cascade.cpp','-o','libcascade.so','-lmvec'],check=True)
 t=time.time()
 with s.Pool(9,initializer=init) as pool:
  for n in [10,0,5,20]:
   a=np.stack(pool.map(run,[(n,b) for b in range(200)],chunksize=1),axis=1)
   assert np.array_equal(a[:,:,:,0],read(n)[0][:,:,[0,2]])
   np.savez_compressed(f'cascade_{n}.npz',counts=a,seeds=np.arange(4101,4301),blocks=np.arange(200),snr=n,receivers=['LS','Learned'],metrics=['hop1','hop2','joint','destination','slicer'],bits=19790)
   print(n,time.time()-t,a.mean((0,1))/19790,flush=True)

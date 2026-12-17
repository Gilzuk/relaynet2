from mobile import *
def rotate(y):
 t=np.cumsum(y*y)
 t[128:]-=t[:-128].copy()
 return y*np.exp(-.5j*np.unwrap(np.angle(t)))
def post(z,b,k):
 if k==2:return np.where(z.real>=0,1.,-1.)
 d=np.empty(len(z))
 a.net(len(z),np.r_[z,np.zeros(5,complex)],weights[b],d,2*k)
 return d
def trial_phase(args):
 i,f,b=args
 x,H,noise=draws(i,f,b)
 signal=channel(np.cumprod(x),H[0],np.zeros(20000,complex))
 out=[]
 for n in snrs:
  u=10**(-n/20);z=rotate(signal+u*noise[0]);w=u*noise[1];row=[]
  for k in range(3):
   r=post(z,b,k)[5:]
   d=post(rotate(channel(r,H[1],w)),b,k)
   row.append(score(x,r,d))
  out.append(row)
 return out
phase_names=['Frozen+P','IQ+P','Slice+P']
if __name__=='__main__':
 start=time.time()
 with s.Pool(8) as pool:
  for i,name in enumerate(profiles):
   for f in freq:
    z=np.array(pool.map(trial_phase,[(i,f,b) for b in range(200)],chunksize=2),dtype=np.uint16)
    np.savez_compressed(f'phase_{name}_{f}.npz',counts=z,methods=phase_names,snrs=snrs,profile=name,doppler=f,bits=19790)
    print(name,f,round(time.time()-start,2),z[:,0,:,3].mean(0)/19790,flush=True)

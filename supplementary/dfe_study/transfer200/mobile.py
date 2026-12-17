from adapt import *
import json
libm=ct.CDLL('./libmobile.so')
libm.mobile.argtypes=[ct.c_int,D,C,C,C];libm.mobile.restype=None
libm.reduced.argtypes=[ct.c_int,C,C,D];libm.reduced.restype=None
profiles=json.load(open('profiles.json'))
freq=[5,70,300];snrs=[10,0,5,15,20]
methods=['Frozen','IQ','V4','RS2','Differential']
grid=np.arange(0,20001,50)
waves={f:np.exp(2j*np.pi*f*np.cos((np.arange(64)+.5)*np.pi/64)[:,None]*grid/1e6)/8 for f in freq}
def pulse(name):
 delay,p=profiles[name];delay=np.array(delay)*(.3 if name.startswith('TDL') else .001)
 t=np.arange(19,-13,-1)[None,:]-delay[:,None]
 with np.errstate(invalid='ignore',divide='ignore'):
  y=np.sinc(t)*np.cos(np.pi*.25*t)/(1-(.5*t)**2)
 y[abs(t)==2]=0;y[abs(t)>12]=0
 power=10**(np.array(p)/10)
 return y*np.sqrt(power[:,None]/power.sum())
Pulses={k:pulse(k) for k in profiles}
def fading(name,f,g):
 P=Pulses[name];shape=len(P),64
 A=(g.normal(size=shape)+1j*g.normal(size=shape))/np.sqrt(2)
 H=A@waves[f]
 if name in ['TDL-D','TDL-E']:H[0]=np.exp(1j*(g.uniform(0,2*np.pi)+2*np.pi*.7*f*grid/1e6))
 return np.ascontiguousarray(H.T@P)
def channel(x,h,noise):
 y=np.empty(len(x),complex)
 libm.mobile(len(x),np.pad(x,(19,12)),h,noise,y)
 return y
def receiver(y,b,k):
 if k<3:return rx(y,b,(0,2,3)[k],3)
 if k==3:
  d=np.empty(len(y))
  libm.reduced(len(y),y,tables[3]*np.exp(.5j*np.angle(np.sum(y[:20]**2))),d)
  return d
 bits=np.where((y[1:]*y[:-1].conj()).real>=0,1.,-1.)
 return np.r_[1.,np.cumprod(bits)]
def draws(i,f,b):
 name=list(profiles)[i]
 g=np.random.default_rng([189622,i,f,b])
 x=g.choice([-1.,1.],20000)
 H=[fading(name,f,g) for j in range(2)]
 noise=[(g.normal(size=m)+1j*g.normal(size=m))/np.sqrt(2) for m in [20000,19995]]
 return x,H,noise
def job(args):
 i,f,b=args
 x,H,noise=draws(i,f,b)
 signal=channel(np.cumprod(x),H[0],np.zeros(20000,complex))
 out=[]
 for n in snrs:
  a=10**(-n/20);y=signal+a*noise[0];w=a*noise[1];row=[]
  for k in range(5):
   r=receiver(y,b,k)[5:]
   d=receiver(channel(r,H[1],w),b,k)
   row.append(score(x,r,d))
  out.append(row)
 return out
if __name__=='__main__':
 start=time.time()
 with s.Pool(8) as pool:
  for i,name in enumerate(profiles):
   for f in freq:
    z=np.array(pool.map(job,[(i,f,b) for b in range(200)],chunksize=2),dtype=np.uint16)
    np.savez_compressed(f'mob_{name}_{f}.npz',counts=z,methods=methods,snrs=snrs,profile=name,doppler=f,bits=19790)
    print(name,f,round(time.time()-start,2),z[:,0,:,3].mean(0)/19790,flush=True)

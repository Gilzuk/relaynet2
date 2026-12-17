from mobile_phase import *
from pathlib import Path
u=ct.CDLL('./liburban.so')
I=ct.c_int
for fn,args in [(u.linkwide,[I,I,D,C,C,C]),(u.matchwide,[I,I,C,C,D]),(u.compact,[I,C,D,D,I,I,I])]:
 fn.argtypes=args;fn.restype=None
nets={(h,d):np.load(f'small_{d}_{h}.npz')['weights'].astype(float) for h,d in [(2,13),(4,13),(8,13),(4,11)]}
nets[12,13]=weights
models=['H2','H4','H8','H12','MLP4','IQ4','IQ12','V4','RS2','Slice','Diff','MF']
scenes=[('ETU',1),('TDL-C',1),('ETU',10),('TDL-C',10),('Echo64',10)]
delays=np.sort(np.r_[0.,np.random.default_rng(6430).uniform(0,10,62),10.])
def pulsewide(name,rate):
 if name=='Echo64':
  t=delays*rate;power=np.exp(-delays/3)
 else:
  d,p=profiles[name];t=np.array(d)*rate*(.3 if name=='TDL-C' else .001);power=10**(np.array(p)/10)
 K=32 if rate==1 else (128 if name=='Echo64' else 80)
 x=np.arange(K-13,-13,-1)[None,:]-t[:,None]
 with np.errstate(invalid='ignore',divide='ignore'):
  a=np.sinc(x)*np.cos(np.pi*x*.25)/(1-(.5*x)**2)
 a[abs(x)==2]=0;a[abs(x)>12]=0
 return a*np.sqrt(power[:,None]/sum(power))
def inputs(name,rate,f,b):
 i=8 if name=='Echo64' else list(profiles).index(name)
 g=np.random.default_rng([189622,i,f,b])
 x=g.choice([-1.,1.],20000)
 P=pulsewide(name,rate)
 W=np.exp(2j*np.pi*f*np.cos((np.arange(64)+.5)*np.pi/64)[:,None]*grid/(rate*1e6))/8
 H=[]
 for j in range(2):
  shape=len(P),64
  A=(g.normal(size=shape)+1j*g.normal(size=shape))/np.sqrt(2)
  H.append(np.ascontiguousarray((A@W).T@P))
 N=[(g.normal(size=m)+1j*g.normal(size=m))/np.sqrt(2) for m in [20000,19995]]
 return x,H,N
def forward(x,h,noise):
 K=h.shape[1];y=np.empty(len(x),complex)
 u.linkwide(len(x),K,np.pad(x,(K-13,12)),h,noise,y)
 return y
def decode(y,h,b,model,z=None):
 if model=='MF':
  K=h.shape[1];v=np.zeros(len(y)+K-1)
  u.matchwide(len(y),K,y,h,v)
  return np.where(v[K-13:-12]>=0,1.,-1.)
 if model in ('V4','RS2','Diff'):return receiver(y,b,{'V4':2,'RS2':3,'Diff':4}[model])
 if z is None:z=rotate(y)
 if model=='Slice':return np.where(z.real>=0,1.,-1.)
 H=int(''.join(i for i in model if i.isdigit()))
 D=11 if model=='MLP4' else 13
 d=np.empty(len(y));u.compact(len(y),np.r_[z,np.zeros(5,complex)],nets[H,D][b],d,2 if model.startswith('IQ') else 0,H,D)
 return d
def run(job):
 name,rate,f,b,n=job
 x,H,N=inputs(name,rate,f,b);a=10**(-n/20)
 y=forward(np.cumprod(x),H[0],a*N[0]);z=rotate(y);row=[]
 for m in models:
  r=decode(y,H[0],b,m,z)[5:]
  d=decode(forward(r,H[1],a*N[1]),H[1],b,m)
  row.append(score(x,r,d))
 return row
if __name__=='__main__':
 start=time.time()
 with s.Pool(8) as pool:
  for n in [10,0,5,15,20]:
   for name,rate in scenes:
    if rate==1 and n!=10:continue
    path=f'urban_{name}_{rate}_{n}.npz'
    if Path(path).exists():continue
    z=np.array(pool.map(run,[(name,rate,f,b,n) for f in freq for b in range(200)],chunksize=2),dtype=np.uint16).reshape(3,200,len(models),4)
    if rate==1:
     for i,f in enumerate(freq):
      old=np.load('mob_counts.npz')[f'{name}_{f}'][:,0]
      ph=np.load('phase_counts.npz')[f'{name}_{f}'][:,0]
      for k,w in [(3,ph[:,0]),(6,ph[:,1]),(7,old[:,2]),(8,old[:,3]),(9,ph[:,2]),(10,old[:,4])]:np.testing.assert_array_equal(z[i,:,k],w)
    np.savez_compressed(path,counts=z,models=models,frequencies=freq,snr=n,profile=name,rate=rate,bits=19790)
    print(path,time.time()-start,z[:,:,:,3].mean((0,1))/19790,flush=True)

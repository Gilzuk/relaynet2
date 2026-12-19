from acquisition import *
teach=ct.CDLL('./libteacher.so').teach
teach.argtypes=[I,I,C,D,D,D,D];teach.restype=None
methods=['DFE','pilots only','self','teacher','gated','corrected']
def learner(y,p,mode,teacher=None):
 d=np.empty(len(y));q=np.empty(len(y))
 teach(len(y),mode,y,p,p if teacher is None else teacher,d,q)
 return d,q
def mask(distributed):
 v=np.zeros(20000,bool)
 if distributed:
  v[:2048]=True
  for j in range(4096,20000,2048):v[j:j+256]=True
 else:v[:4096]=True
 assert sum(v)==4096
 return v
def observed(case,b,snr=10):
 name='ETU' if case=='ETU' else 'Echo64'
 f=300 if case=='fast' else 70
 x,H,N=inputs(name,10,f,b)
 t=np.cumprod(x)
 if case in ['jump','fixed']:
  # Nonperiodic deterministic switching schedule on hop one. For fixed
  # use a completely specified path pattern with no random fading.
  if case=='fixed':
   i=np.arange(64)
   P=pulsewide(name,10)
   H=[np.tile(np.exp(1j*(.47+j*.61)*(i+1)**2)@P,(401,1)) for j in (0,1)]
  h=H[0];a=h.copy();c=h.copy()
  delay=h.shape[1]-13-np.arange(h.shape[1])
  a[:,delay>=10]*=-.8
  c[:,delay<22]*=.15
  c[:,delay>=22]*=1j
  signal=forward(t,h,N[0]*10**(-snr/20))
  for start,end,G in [(7600,13700,a),(13700,20000,c)]:
   signal[start:end]=forward(t,G,N[0]*10**(-snr/20))[start:end]
 else:signal=forward(t,H[0],N[0]*10**(-snr/20))
 return t,signal,H[1],N[1]*10**(-snr/20)
bins=np.unique(np.r_[0,2048,4096,4352,5000,6144,6400,7000,7600,7728,7984,8192,8448,8704,9216,10240,10496,12288,12544,13000,13700,13828,14084,14336,14592,14848,15360,16384,16640,18432,18688,19776])
def run_one(job):
 case,b,snr,only=(*job,10,False) if len(job)==2 else job
 t,y,h,n=observed(case,b,snr)
 rows=[]
 for distributed in ([True] if only else [False,True]):
  m=mask(distributed);p=np.where(m,t,0.)
  dd,qq=learner(y,p,-1)
  seq=[]
  for mode in range(-1,5):
   r,q=(dd,qq) if mode<0 else learner(y,p,mode,qq)
   v=forward(np.where(m,t,r),h,n)
   de,qe=learner(v,p,-1)
   e=de if mode<0 else learner(v,p,mode,qe)[0]
   def err(z):
    zz=np.where(m,t,z)*t
    return zz!=np.r_[1.,zz[:-1]]
   vals=np.stack([err(r),err(e),abs(qq)>=.65,(abs(q)<.35)&(abs(qq)>=.65)&((q>=0)!=(qq>=0))],axis=1)
   seq.append(np.diff(np.r_[np.zeros((1,4)),vals.cumsum(0)][bins],axis=0))
  rows.append(seq)
 return rows
if __name__=='__main__':
 start=time.time()
 with s.Pool(8) as pool:
  for case in ['jump','fixed','slow','fast','ETU']:
   path=f'teacher_{case}.npz'
   if Path(path).exists():continue
   z=np.array(pool.map(run_one,[(case,b) for b in range(200)],chunksize=2),dtype=np.uint16)
   np.savez_compressed(path,counts=z,bins=bins,methods=methods,case=case)
   print(case,round(time.time()-start,1),z[:,:,:,bins[:-1]>=4096,1].sum(-1).mean(0)/15680,flush=True)
